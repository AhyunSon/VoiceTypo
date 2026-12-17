"""Session-scoped streaming recognizer + a batch helper that is guaranteed to agree with it.

One StreamingVowelRecognizer instance per connection: it holds per-session state (energy
calibration, ring buffers for causal smoothing and for the 200ms stability window). The
VowelModel itself is loaded once per process and shared read-only across sessions.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from . import config, features


class SampleRateError(ValueError):
    pass


def check_sample_rate(sr: int) -> None:
    if sr != config.SAMPLE_RATE:
        raise SampleRateError(f"expected {config.SAMPLE_RATE} Hz input, got {sr} Hz")


def calibration_ref_rms(wav: np.ndarray, sample_rate: int) -> float:
    """Energy reference from one 'normal pitch a' calibration recording (median frame RMS)."""
    check_sample_rate(sample_rate)
    wav = np.asarray(wav, dtype=np.float64)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    frames = features.frame_signal(wav)
    rms = features.frame_rms(frames)
    if rms.size == 0:
        raise ValueError("calibration recording too short to extract any frame")
    return float(np.median(rms))


class StreamingVowelRecognizer:
    def __init__(self, model, gender: str | None = None):
        self.model = model
        self.gender = gender
        self.ref_rms: float | None = None
        self.reset()

    # -- calibration ---------------------------------------------------------------
    def calibrate(self, wav: np.ndarray, sample_rate: int) -> float:
        """One-shot calibration from a full 'normal pitch a' recording. Returns ref_rms
        so the caller can persist it and reuse via set_energy_ref on reconnect."""
        self.ref_rms = calibration_ref_rms(wav, sample_rate)
        return self.ref_rms

    def set_energy_ref(self, ref_rms: float) -> None:
        self.ref_rms = float(ref_rms)

    # -- session state ---------------------------------------------------------------
    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float64)
        self._raw_history: deque[np.ndarray] = deque(maxlen=config.SMOOTH_FRAMES)
        self._posterior_history: deque[np.ndarray] = deque(maxlen=config.STABLE_FRAMES)
        self._classes: list[str] | None = None

    # -- streaming ---------------------------------------------------------------
    def push(self, chunk: np.ndarray) -> list[dict]:
        """chunk: 1-D float samples at config.SAMPLE_RATE, any length. Returns one result
        dict per newly completed 10ms frame (0, 1, or many, depending on chunk length)."""
        if self.ref_rms is None:
            raise RuntimeError("call calibrate() or set_energy_ref() before push()")

        chunk = np.asarray(chunk, dtype=np.float64)
        if chunk.ndim > 1:
            chunk = chunk.mean(axis=1)
        self._pending = np.concatenate([self._pending, chunk])

        results = []
        while len(self._pending) >= config.FRAME_LEN:
            frame = self._pending[: config.FRAME_LEN]
            self._pending = self._pending[config.HOP_LEN :]
            results.append(self._process_frame(frame))
        return results

    def _process_frame(self, frame: np.ndarray) -> dict:
        log_mel = features.log_mel_energies(frame[None, :])
        mfcc = features.mfcc_from_log_mel(log_mel)[0]
        rms = features.frame_rms(frame[None, :])[0]
        rel_db = features.rel_energy_db(np.array([rms]), self.ref_rms)[0]
        raw = np.concatenate([mfcc, [rel_db]])

        self._raw_history.append(raw)
        smoothed = np.mean(self._raw_history, axis=0)

        classes, probs = self.model.predict_proba(smoothed[None, :], gender=self.gender)
        probs = probs[0]
        self._classes = classes

        self._posterior_history.append(probs)
        avg_probs = np.mean(self._posterior_history, axis=0)

        order = np.argsort(avg_probs)[::-1]
        top, runner_up = order[0], order[1] if len(order) > 1 else order[0]
        stable_conf = float(avg_probs[top])
        runner_up_conf = float(avg_probs[runner_up])

        return {
            "vowel": classes[top],
            "margin": stable_conf - runner_up_conf,
            "stable_conf": stable_conf,
            "confident": stable_conf >= config.CONFIDENT_THRESHOLD,
            "runner_up": classes[runner_up],
            "runner_up_conf": runner_up_conf,
            "rel_db": float(rel_db),
            "probs": {c: float(p) for c, p in zip(classes, avg_probs)},
        }


def batch_proba(wav: np.ndarray, model, ref_rms: float, gender: str | None = None) -> list[dict]:
    """Whole-utterance, vectorized pass that must reproduce StreamingVowelRecognizer.push()
    frame-for-frame (see selftest: streaming vs batch agreement, ~1e-14 tolerance).

    Deliberately re-implemented with array ops rather than by calling push() in a loop, so it
    is an independent check on the incremental deque-based streaming code, not the same code
    path with a different entry point.
    """
    wav = np.asarray(wav, dtype=np.float64)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    extracted = features.extract_frame_features(wav, ref_rms)
    feat = extracted["feat"]  # causally-smoothed MFCC+energy, (T, N_MFCC+1)
    rel_db = extracted["rel_db"]
    if feat.shape[0] == 0:
        return []

    classes, raw_probs = model.predict_proba(feat, gender=gender)  # (T, n_classes), per-frame
    avg_probs = features.causal_moving_average(raw_probs, window=config.STABLE_FRAMES)

    order = np.argsort(avg_probs, axis=1)[:, ::-1]
    top, runner_up = order[:, 0], order[:, 1] if order.shape[1] > 1 else order[:, 0]
    rows = np.arange(avg_probs.shape[0])
    stable_conf = avg_probs[rows, top]
    runner_up_conf = avg_probs[rows, runner_up]

    results = []
    for i in range(avg_probs.shape[0]):
        results.append(
            {
                "vowel": classes[top[i]],
                "margin": float(stable_conf[i] - runner_up_conf[i]),
                "stable_conf": float(stable_conf[i]),
                "confident": bool(stable_conf[i] >= config.CONFIDENT_THRESHOLD),
                "runner_up": classes[runner_up[i]],
                "runner_up_conf": float(runner_up_conf[i]),
                "rel_db": float(rel_db[i]),
                "probs": {c: float(p) for c, p in zip(classes, avg_probs[i])},
            }
        )
    return results


def utterance_vote(frame_results: list[dict]) -> str:
    """Utterance-level decision: majority vote of the per-frame 'vowel' field."""
    counts: dict[str, int] = {}
    for r in frame_results:
        counts[r["vowel"]] = counts.get(r["vowel"], 0) + 1
    return max(counts, key=counts.get)
