"""Frame-level feature extraction: MFCC(c1..c12) + calibration-relative energy.

Everything here is pure numpy/scipy so streaming.py never needs sklearn at inference time.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import rfft

from . import config

_EPS = 1e-10


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _n_fft_for_frame(frame_len: int) -> int:
    n = 1
    while n < frame_len:
        n *= 2
    return n


N_FFT = _n_fft_for_frame(config.FRAME_LEN)


def build_mel_filterbank(
    n_mels: int = config.N_MELS,
    n_fft: int = N_FFT,
    sample_rate: int = config.SAMPLE_RATE,
    fmin: float = config.MEL_FMIN,
    fmax: float = config.MEL_FMAX,
) -> np.ndarray:
    """Returns (n_mels, n_fft//2 + 1) triangular mel filterbank (HTK mel scale)."""
    mel_min, mel_max = hz_to_mel(fmin), hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bin_points = np.clip(bin_points, 0, n_fft // 2)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        if center == left:
            center += 1
        if right == center:
            right += 1
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / (right - center)
    return fb


_MEL_FB = build_mel_filterbank()


def _dct2_matrix(n_mfcc: int, n_mels: int) -> np.ndarray:
    """DCT-II basis, rows 1..n_mfcc (row 0 / c0 is intentionally excluded)."""
    n = np.arange(n_mels)
    basis = np.zeros((n_mfcc, n_mels), dtype=np.float64)
    for k in range(1, n_mfcc + 1):
        basis[k - 1] = np.cos(np.pi / n_mels * (n + 0.5) * k)
    basis *= np.sqrt(2.0 / n_mels)
    return basis


_DCT = _dct2_matrix(config.N_MFCC, config.N_MELS)

_WINDOW = np.hamming(config.FRAME_LEN)


def frame_signal(x: np.ndarray, frame_len: int = config.FRAME_LEN, hop_len: int = config.HOP_LEN) -> np.ndarray:
    """(num_frames, frame_len) view, dropping any trailing partial frame. No lookahead beyond the frame itself."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < frame_len:
        return np.zeros((0, frame_len), dtype=np.float64)
    num_frames = 1 + (len(x) - frame_len) // hop_len
    frames = np.empty((num_frames, frame_len), dtype=np.float64)
    for i in range(num_frames):
        start = i * hop_len
        frames[i] = x[start : start + frame_len]
    return frames


def frame_rms(frames: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + _EPS)


def log_mel_energies(frames: np.ndarray) -> np.ndarray:
    """(num_frames, N_MELS) log mel energy."""
    if frames.shape[0] == 0:
        return np.zeros((0, config.N_MELS), dtype=np.float64)
    windowed = frames * _WINDOW
    spectrum = np.abs(rfft(windowed, n=N_FFT, axis=1)) ** 2
    mel_energy = spectrum @ _MEL_FB.T
    return np.log(mel_energy + _EPS)


def mfcc_from_log_mel(log_mel: np.ndarray) -> np.ndarray:
    """(num_frames, N_MFCC) = c1..c12."""
    if log_mel.shape[0] == 0:
        return np.zeros((0, config.N_MFCC), dtype=np.float64)
    return log_mel @ _DCT.T


def causal_moving_average(x: np.ndarray, window: int = config.SMOOTH_FRAMES) -> np.ndarray:
    """Causal moving average over the current frame and up to (window-1) past frames.

    No future frames are used so this is safe to apply identically in streaming (0 added latency).
    """
    if x.shape[0] == 0:
        return x
    csum = np.cumsum(x, axis=0)
    out = np.empty_like(x, dtype=np.float64)
    for i in range(x.shape[0]):
        lo = max(0, i - window + 1)
        count = i - lo + 1
        total = csum[i] - (csum[lo - 1] if lo > 0 else 0.0)
        out[i] = total / count
    return out


def rel_energy_db(rms: np.ndarray, ref_rms: float) -> np.ndarray:
    ref = max(float(ref_rms), _EPS)
    return 20.0 * np.log10(np.maximum(rms, _EPS) / ref)


def extract_frame_features(wav: np.ndarray, ref_rms: float | None) -> dict:
    """Extract raw (unsmoothed) + smoothed per-frame features for a single waveform.

    Returns dict with:
      mfcc        (num_frames, N_MFCC) raw MFCC, c1..c12
      rms         (num_frames,) raw per-frame RMS (linear, not dB)
      rel_db      (num_frames,) energy relative to ref_rms, in dB (NaN-free only if ref_rms given)
      feat        (num_frames, N_MFCC + 1) smoothed [mfcc | rel_db], ready for the model
    """
    frames = frame_signal(wav)
    log_mel = log_mel_energies(frames)
    mfcc = mfcc_from_log_mel(log_mel)
    rms = frame_rms(frames)

    raw = mfcc.copy()
    rel_db = None
    if ref_rms is not None:
        rel_db = rel_energy_db(rms, ref_rms)
        raw = np.concatenate([mfcc, rel_db[:, None]], axis=1) if mfcc.shape[0] else np.zeros((0, config.N_MFCC + 1))

    feat = causal_moving_average(raw) if ref_rms is not None else None

    return {"mfcc": mfcc, "rms": rms, "rel_db": rel_db, "feat": feat}
