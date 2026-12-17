"""Log-mel speaker/utterance data prep for the CNN.

Energy relativization (the one normalization that has ever worked on this project):
every band of every frame has the single scalar 2*log(ref_rms) subtracted, where
ref_rms is the speaker's own calibration-recording median frame RMS (streaming.
calibration_ref_rms). Power ~ rms^2, so log(power) ~ 2*log(rms) -- subtracting
2*log(ref_rms) uniformly from all N_MELS bands is the log-domain equivalent of
dividing the waveform by ref_rms. It normalizes level only and leaves spectral shape
untouched. Per-band mean subtraction, CMVN, and per-utterance normalization have all
already been tried on this project and made accuracy worse -- do not add them here.

Frame windows are causal: frame t's input is frames [t-WINDOW .. t] (WINDOW=20 past
frames + the current one = WINDOW_SIZE=21), never future frames, so there is zero added
streaming latency. At the start of an utterance we left-pad by replicating frame 0.

Windows are sliced lazily (FrameWindowDataset) from stored per-utterance (T, N_MELS)
arrays rather than materialized up front: 32 speakers x ~9400 frames x 21 x 40 float32
would be about 1GB if every window were stored independently.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from . import config, dataset, features, nucleus, streaming
from .pipeline import load_wav_mono

WINDOW = 20  # causal context: this many PAST frames, plus the current frame
WINDOW_SIZE = WINDOW + 1  # 21 frames total fed to the CNN

GENDER_INDEX = {"M": 0, "F": 1}


@dataclass
class SpeakerUtteranceData:
    speaker_id: str
    gender: str
    ref_rms: float
    tokens_logmel: list  # list of (Token, log_mel_rel (T, N_MELS) float32)
    # Per-token nucleus/silence/transition frame classification, aligned 1:1 by index
    # with tokens_logmel (same length, each entry same length as that token's log_mel_rel).
    # Only consulted by FrameWindowDataset(..., label_policy="nucleus"); harmless to
    # compute unconditionally (cheap, same as pipeline.SpeakerFeatures.frame_classes).
    frame_classes: list


def _log_mel_rel(wav: np.ndarray, ref_rms: float) -> np.ndarray:
    frames = features.frame_signal(wav)
    log_mel = features.log_mel_energies(frames)
    if log_mel.shape[0] == 0:
        return log_mel.astype(np.float32)
    shift = 2.0 * np.log(max(float(ref_rms), 1e-10))
    return (log_mel - shift).astype(np.float32)


def build_speaker_utterances(speaker_tokens: list) -> SpeakerUtteranceData:
    calib = dataset.calibration_token(speaker_tokens)
    if calib is None:
        raise ValueError(f"speaker {speaker_tokens[0].speaker_id} has no calibration ('N'/'a') recording")
    wav_calib = load_wav_mono(calib.wav_path)
    ref_rms = streaming.calibration_ref_rms(wav_calib, config.SAMPLE_RATE)

    tokens_logmel = []
    frame_classes = []
    for t in speaker_tokens:
        wav = load_wav_mono(t.wav_path)
        logmel = _log_mel_rel(wav, ref_rms)
        tokens_logmel.append((t, logmel))
        # Computed for every token (cheap, and harmless for calibration/silence tokens
        # that FrameWindowDataset never consults it for) so it's available regardless of
        # which label_policy a later FrameWindowDataset construction asks for. frame_signal
        # is called with identical defaults in both _log_mel_rel and classify_frames, so
        # this aligns 1:1 with logmel's frame axis.
        frame_classes.append(nucleus.classify_frames(wav))

    return SpeakerUtteranceData(
        speaker_id=speaker_tokens[0].speaker_id,
        gender=speaker_tokens[0].gender,
        ref_rms=ref_rms,
        tokens_logmel=tokens_logmel,
        frame_classes=frame_classes,
    )


def build_all_speaker_utterances(data_dir) -> dict:
    tokens = dataset.load_dataset(data_dir)
    groups = dataset.group_by_speaker(tokens)
    return {spk_id: build_speaker_utterances(toks) for spk_id, toks in groups.items()}


def causal_pad(logmel: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Left-pad (T, n_mels) by replicating frame 0, `window` times -> (T+window, n_mels)."""
    if logmel.shape[0] == 0:
        return logmel
    pad = np.repeat(logmel[:1], window, axis=0)
    return np.concatenate([pad, logmel], axis=0)


def windows_for_utterance(logmel: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(T, WINDOW_SIZE, N_MELS) causal windows of the *normalized* log-mel for one utterance,
    ready to be fed to the CNN as (T, 1, WINDOW_SIZE, N_MELS). Used at inference time, where we
    want every frame of one utterance scored in a single batch."""
    n_mels = logmel.shape[1] if logmel.ndim == 2 else config.N_MELS
    if logmel.shape[0] == 0:
        return np.zeros((0, WINDOW_SIZE, n_mels), dtype=np.float32)
    norm = (logmel - mean) / std
    padded = causal_pad(norm, WINDOW)
    T = logmel.shape[0]
    out = np.empty((T, WINDOW_SIZE, n_mels), dtype=np.float32)
    for t in range(T):
        out[t] = padded[t : t + WINDOW_SIZE]
    return out


def compute_scaling(
    speaker_data: dict, speaker_ids, vowel_set: str, include_calibration: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Per-band (N_MELS,) mean/std of log_mel_rel frames, computed from the given (training-only)
    speakers. Per-band, not scalar: each mel band has a different natural energy level, and the
    per-band variant is the straightforward choice here (CNN inputs are already a 2D time-freq
    grid, so standardizing each frequency band independently is the natural analogue of per-band
    normalization used elsewhere in audio CNNs -- nothing fancier than that)."""
    labels = set(dataset.vowel_set_labels(vowel_set))
    chunks = []
    for sid in speaker_ids:
        sd = speaker_data[sid]
        for tok, logmel in sd.tokens_logmel:
            if tok.label not in labels:
                continue
            if tok.is_calibration and not include_calibration:
                continue
            if logmel.shape[0] == 0:
                continue
            chunks.append(logmel)
    if not chunks:
        raise ValueError("no frames available to compute scaling constants")
    all_frames = np.concatenate(chunks, axis=0)
    mean = all_frames.mean(axis=0).astype(np.float32)
    std = all_frames.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1e-6, std).astype(np.float32)
    return mean, std


class FrameWindowDataset:
    """torch Dataset of (window, label_idx, gender_idx). Built lazily: stores one normalized,
    causally-padded (T+WINDOW, N_MELS) array per utterance and slices the (WINDOW_SIZE, N_MELS)
    window for frame t out of it in __getitem__, instead of materializing every window.

    label_policy affects TRAINING TARGETS ONLY, with semantics identical to
    pipeline.SpeakerFeatures.stacked (see nucleus.py / pipeline.py for the rationale):
      "whole"   -- every frame of every included token keeps the token's own label. This
                   is the original behavior and must reproduce it exactly.
      "nucleus" -- for a vowel recording (not tok.is_silence): nucleus frames keep the
                   vowel label, silence frames become config.SILENCE_LABEL, and transition
                   frames are dropped entirely as training TARGETS. Silence recordings
                   (tok.is_silence) are unaffected and keep every frame as today.

    Critically, dropping a frame as a target does not remove it from the causal window
    sequence: self._padded stores every frame of the recording (unfiltered), so the window
    for a kept frame t is still built from the original contiguous frames t-20..t -- only
    the set of (utterance, frame) pairs that appear as dataset *items* changes.
    """

    def __init__(
        self,
        speaker_data: dict,
        speaker_ids,
        vowel_set: str,
        labels: list,
        mean: np.ndarray,
        std: np.ndarray,
        include_calibration: bool = True,
        label_policy: str = "whole",
    ):
        if label_policy not in ("whole", "nucleus"):
            raise ValueError(f"unknown label_policy: {label_policy!r}")

        self.labels = list(labels)
        self.label_to_idx = {l: i for i, l in enumerate(self.labels)}
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

        allowed = set(dataset.vowel_set_labels(vowel_set))
        self._padded = []  # list of (T+WINDOW, N_MELS) float32 arrays, already normalized
        self._gender_idx_by_u = []  # per-utterance gender index
        # One entry per training TARGET frame: (utterance_index, frame_t, label_idx).
        # Built after self._padded/_gender_idx_by_u for a given utterance so u is a valid
        # index into them; transition frames under "nucleus" simply never get an entry.
        self._items: list[tuple[int, int, int]] = []

        for sid in speaker_ids:
            sd = speaker_data[sid]
            g_idx = GENDER_INDEX.get(sd.gender, 0)
            for tok_i, (tok, logmel) in enumerate(sd.tokens_logmel):
                if tok.label not in allowed:
                    continue
                if tok.is_calibration and not include_calibration:
                    continue
                T = logmel.shape[0]
                if T == 0:
                    continue
                norm = (logmel - self.mean) / self.std
                padded = causal_pad(norm, WINDOW)
                u = len(self._padded)
                self._padded.append(padded)
                self._gender_idx_by_u.append(g_idx)

                if label_policy == "whole" or tok.is_silence:
                    label_idx = self.label_to_idx[tok.label]
                    self._items.extend((u, t, label_idx) for t in range(T))
                else:
                    # label_policy == "nucleus" on a vowel (non-silence) recording.
                    frame_cls = sd.frame_classes[tok_i]
                    vowel_idx = self.label_to_idx[tok.label]
                    sil_idx = self.label_to_idx[config.SILENCE_LABEL]
                    for t, c in enumerate(frame_cls):
                        if c == "nucleus":
                            self._items.append((u, t, vowel_idx))
                        elif c == "silence":
                            self._items.append((u, t, sil_idx))
                        # "transition": dropped as a training target. Frame t itself is
                        # still present in self._padded[u], so it still serves as PAST
                        # context for later frames' causal windows.

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int):
        import torch

        u, t, label_idx = self._items[idx]
        window = self._padded[u][t : t + WINDOW_SIZE]
        x = torch.from_numpy(window.copy()).unsqueeze(0)  # (1, WINDOW_SIZE, N_MELS)
        return x, label_idx, self._gender_idx_by_u[u]

    def class_frame_counts(self, n_classes: int) -> np.ndarray:
        counts = np.zeros(n_classes, dtype=np.float64)
        for _u, _t, label_idx in self._items:
            counts[label_idx] += 1
        return counts


def build_arrays(
    speaker_data: dict,
    speaker_ids,
    vowel_set: str,
    labels: list,
    mean: np.ndarray,
    std: np.ndarray,
    include_calibration: bool = True,
):
    """Eagerly stacked (N, WINDOW_SIZE, N_MELS) X, (N,) y, (N,) g arrays, for callers that want
    everything materialized at once rather than the lazy FrameWindowDataset above. Not used by
    train_cnn.py (which prefers the lazy dataset for memory), but provided per spec for ad hoc
    use -- fine for one speaker or a handful, avoid for the full 32-speaker set."""
    allowed = set(dataset.vowel_set_labels(vowel_set))
    label_to_idx = {l: i for i, l in enumerate(labels)}
    X_parts, y_parts, g_parts = [], [], []
    for sid in speaker_ids:
        sd = speaker_data[sid]
        g_idx = GENDER_INDEX.get(sd.gender, 0)
        for tok, logmel in sd.tokens_logmel:
            if tok.label not in allowed:
                continue
            if tok.is_calibration and not include_calibration:
                continue
            windows = windows_for_utterance(logmel, mean, std)
            if windows.shape[0] == 0:
                continue
            X_parts.append(windows)
            y_parts.append(np.full(windows.shape[0], label_to_idx[tok.label], dtype=np.int64))
            g_parts.append(np.full(windows.shape[0], g_idx, dtype=np.int64))
    if not X_parts:
        return (
            np.zeros((0, WINDOW_SIZE, config.N_MELS), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    return np.concatenate(X_parts), np.concatenate(y_parts), np.concatenate(g_parts)
