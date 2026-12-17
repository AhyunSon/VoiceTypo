"""Shared speaker-level feature extraction used by train.py, evaluate.py, and selftest.py."""
from __future__ import annotations

import numpy as np
import soundfile as sf

from . import config, dataset, features, nucleus, streaming


def load_wav_mono(path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float64")
    streaming.check_sample_rate(sr)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


class SpeakerFeatures:
    """ref_rms + per-token smoothed feature frames for one speaker, keyed by their own
    calibration recording (mirrors exactly what happens at the exhibit: one calibration,
    everything else measured relative to it)."""

    def __init__(
        self,
        speaker_id: str,
        gender: str,
        ref_rms: float,
        tokens_feats: list[tuple],
        frame_classes: list | None = None,
    ):
        self.speaker_id = speaker_id
        self.gender = gender
        self.ref_rms = ref_rms
        self.tokens_feats = tokens_feats  # list of (Token, feat (T, N_MFCC+1))
        # Per-token nucleus/silence/transition frame classification, aligned 1:1 by index
        # with tokens_feats (same length, each entry same length as that token's feat).
        # Only used by stacked(..., label_policy="nucleus"); None entries are never read
        # because "whole" never touches this and silence tokens never touch this either.
        self.frame_classes = frame_classes

    def stacked(
        self,
        vowel_set: str,
        include_calibration: bool,
        label_policy: str = "whole",
        exclude_qc_failed: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Concatenate frames across tokens into (X, y) for the given vowel_set.

        label_policy affects TRAINING LABELS ONLY (this method is never called for
        evaluation -- evaluate.run_loso scores held-out tokens directly via batch_proba,
        bypassing stacked() entirely):
          "whole"   -- every frame of every included token keeps the token's own label.
                       This is the original behavior and must reproduce it exactly.
          "nucleus" -- for a vowel recording (not tok.is_silence): nucleus frames keep
                       the vowel label, silence frames become config.SILENCE_LABEL, and
                       transition frames are dropped entirely. Silence recordings
                       (tok.is_silence) are unaffected and keep every frame as today.

        exclude_qc_failed affects TRAINING DATA ONLY and defaults to off: when True, tokens
        with tok.qc_passed == False (collector-flagged, force-accepted recordings) are
        dropped from this speaker's contribution entirely. The evaluation/test set is built
        elsewhere (evaluate.run_loso's held-out loop) and is never touched by this flag.
        """
        if label_policy not in ("whole", "nucleus"):
            raise ValueError(f"unknown label_policy: {label_policy!r}")

        labels = set(dataset.vowel_set_labels(vowel_set))
        X_parts, y_parts = [], []
        for idx, (tok, feat) in enumerate(self.tokens_feats):
            if tok.label not in labels:
                continue
            if tok.is_calibration and not include_calibration:
                continue
            if exclude_qc_failed and not tok.qc_passed:
                continue

            if label_policy == "whole" or tok.is_silence:
                X_parts.append(feat)
                y_parts.append(np.full(feat.shape[0], tok.label))
                continue

            # label_policy == "nucleus" on a vowel (non-silence) recording.
            frame_cls = self.frame_classes[idx]
            nucleus_mask = frame_cls == "nucleus"
            silence_mask = frame_cls == "silence"
            # transition frames (frame_cls == "transition") are excluded entirely.
            if np.any(nucleus_mask):
                X_parts.append(feat[nucleus_mask])
                y_parts.append(np.full(int(nucleus_mask.sum()), tok.label))
            if np.any(silence_mask):
                X_parts.append(feat[silence_mask])
                y_parts.append(np.full(int(silence_mask.sum()), config.SILENCE_LABEL))

        if not X_parts:
            return np.zeros((0, 0)), np.zeros((0,), dtype=object)
        return np.concatenate(X_parts), np.concatenate(y_parts)


def build_speaker_features(speaker_tokens: list) -> SpeakerFeatures:
    calib = dataset.calibration_token(speaker_tokens)
    if calib is None:
        raise ValueError(f"speaker {speaker_tokens[0].speaker_id} has no calibration ('N'/'a') recording")
    wav_calib = load_wav_mono(calib.wav_path)
    ref_rms = streaming.calibration_ref_rms(wav_calib, config.SAMPLE_RATE)

    tokens_feats = []
    frame_classes = []
    for t in speaker_tokens:
        wav = load_wav_mono(t.wav_path)
        feat = features.extract_frame_features(wav, ref_rms)["feat"]
        tokens_feats.append((t, feat))
        # Computed for every token (cheap, and harmless for calibration/silence tokens
        # that stacked() never consults it for) so it's available regardless of which
        # label_policy a later stacked() call asks for.
        frame_classes.append(nucleus.classify_frames(wav))

    return SpeakerFeatures(
        speaker_id=speaker_tokens[0].speaker_id,
        gender=speaker_tokens[0].gender,
        ref_rms=ref_rms,
        tokens_feats=tokens_feats,
        frame_classes=frame_classes,
    )


def build_all_speaker_features(data_dir) -> dict[str, SpeakerFeatures]:
    tokens = dataset.load_dataset(data_dir)
    groups = dataset.group_by_speaker(tokens)
    return {spk_id: build_speaker_features(toks) for spk_id, toks in groups.items()}
