"""Causal, per-speaker-calibrated F0 (pitch) tracking for the color pipeline.

Independent of the vowel-recognition path (``streaming.py`` / ``features.py``): it reads the
same 48kHz audio frames but never touches MFCC, the model, or energy calibration. Vowel shape
and pitch color are deliberately separate pipelines sharing only raw samples.

Algorithm choice: autocorrelation (ACF), not YIN/CMNDF.
  1. The 704-recording ``medianF0Hz`` ground truth we validate against (see
     ``pitch_validate.py``) was produced by ``voice_collector/src/audio/analysis.ts``, which is
     itself ACF-based (DC removal, energy-normalized correlation, "first local peak >= 90% of
     max" picking, parabolic interpolation). Using the same algorithm family means any gap we
     measure against that ground truth is attributable to implementation/parameter differences
     (window length, decimation, causality) rather than to comparing two unrelated estimators.
  2. The "first local peak at 90% of the global max" rule is already a built-in octave-error
     guard (it prefers the shortest lag that is nearly as strong as the best one, i.e. the
     fundamental rather than a sub-harmonic), and it composes naturally with the
     calibration-based +/-1-octave search restriction added below.
  3. It is cheap: computed here via one short FFT per 10ms hop, comfortably under the <1ms
     latency budget (see validation item 4).

Window length: 50ms causal, not the vowel path's 25ms. The lowest male speaker in our dataset
is ~88Hz (11.4ms period) -- a 25ms window would contain only ~2 periods, too few for a reliable
autocorrelation peak. 50ms gives ~4 periods even at 88Hz while staying small enough that pitch
changes within the window are negligible for this application.

Octave-error suppression: generic pitch trackers sweep a wide band (60-500Hz here, matching the
collection app's F0_MIN_HZ/F0_MAX_HZ) and are prone to picking a sub-harmonic or first harmonic.
We have information most trackers lack: the visitor's one-shot "normal pitch a" calibration
gives their own reference F0. An ablation on 704 recordings showed that a calibration-based
+/-1-octave search restriction is NET HARMFUL: unrestricted search achieved 0.0% octave-error rate
while +/-1-octave restriction achieved 3.3%. The cause is that some speakers' high-pitch utterances
reach ~2 octaves above their own calibration reference (e.g., one speaker's reference 110 Hz with
high-pitch recording ~412 Hz, a 3.7x ratio), which excludes the true F0 and locks onto a
sub-harmonic. For this reason the restriction is DISABLED BY DEFAULT. It remains available via
the ``octave_restrict`` parameter if live conditions warrant recovery (e.g., if noisier
exhibition audio produces unexpected octave errors); pass ``octave_restrict=1.0`` to restore
the old +/-1-octave behavior. See the ablation in pitch_validate.py.

On top of the per-window restricted-band ACF estimate, a causal median filter is applied over
the last ~5 voiced estimates (~50ms at the 10ms hop): isolated octave slips are typically a
single outlier frame surrounded by correct neighbors, and a median (unlike a mean) removes a
lone outlier without being dragged toward it.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Optional

import numpy as np

from . import config, features
from .streaming import SampleRateError, check_sample_rate  # reuse the vowel path's SR guard

__all__ = [
    "SampleRateError",
    "check_sample_rate",
    "StreamingPitchTracker",
    "batch_f0",
    "calibration_ref_f0",
    "median_f0_over_recording",
    "F0_MIN_HZ",
    "F0_MAX_HZ",
    "VOICED_THRESHOLD",
    "PITCH_FRAME_LEN",
    "PITCH_FRAME_MS",
    "MEDIAN_FRAMES",
    "DEFAULT_SPAN_SEMITONES",
]

# ── constants (mirrors voice_collector/src/constants.ts F0_* where noted) ──
F0_MIN_HZ = 60.0
F0_MAX_HZ = 500.0
VOICED_THRESHOLD = 0.35  # mirrors analysis.ts F0_VOICED_THRESHOLD

PITCH_FRAME_MS = 50.0
PITCH_FRAME_LEN = round(config.SAMPLE_RATE * PITCH_FRAME_MS / 1000.0)  # 2400 samples @ 48kHz
# Hop matches the vowel path's hop so one chunk of audio drives both trackers in lockstep.
PITCH_HOP_LEN = config.HOP_LEN  # 480 samples = 10ms @ 48kHz

MEDIAN_FRAMES = round(50.0 / config.HOP_MS)  # 5 frames = 50ms causal median window

# Decimate before autocorrelation, mirroring analysis.ts's own decimate-then-ACF approach:
# cuts the FFT size ~4x and keeps the Nyquist (6kHz at this target) far above F0_MAX_HZ.
_DECIMATE_TARGET_HZ = 12000.0

DEFAULT_SPAN_SEMITONES = 5.0  # +/-5 semitone starting half-width for both span modes

_SPAN_MODES = ("adaptive", "fixed")


def _mono(wav: np.ndarray) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float64)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def _decimate(x: np.ndarray, sample_rate: float, target_rate: float) -> tuple[np.ndarray, float]:
    """Box-car (moving-average) anti-alias filter, then integer-factor subsample.

    Vectorized equivalent of analysis.ts's decimate(): same averaging-then-subsampling idea,
    done with a reshape instead of a per-sample loop.
    """
    factor = max(1, int(sample_rate // target_rate))
    if factor == 1:
        return x, sample_rate
    out_len = len(x) // factor
    if out_len == 0:
        return x, sample_rate
    trimmed = x[: out_len * factor].reshape(out_len, factor)
    return trimmed.mean(axis=1), sample_rate / factor


def _autocorr_linear(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Linear (non-circular) autocorrelation for lags 0..max_lag via zero-padded FFT.

    ac[lag] = sum_{i=0}^{n-1-lag} x[i] * x[i+lag]  -- the same quantity analysis.ts's frameF0
    computes with an explicit loop ("sum"), just computed in O(n log n) instead of O(n*lags).
    """
    n = x.shape[0]
    size = 1
    while size < 2 * n:
        size *= 2
    spec = np.fft.rfft(x, n=size)
    ac = np.fft.irfft(spec * np.conj(spec), n=size)
    return ac[: max_lag + 1].real


def _frame_f0(frame: np.ndarray, rate: float, min_lag: int, max_lag: int) -> Optional[float]:
    """Single-frame ACF pitch estimate. Returns None if unvoiced or no valid peak.

    Mirrors analysis.ts's frameF0: DC removal, energy normalization with a length-correction
    factor (shorter lags see more overlapping samples than longer ones), "first local peak
    >= 90% of global max" picking (octave guard), parabolic interpolation for sub-sample lag
    precision.
    """
    frame_len = frame.shape[0]
    mean = float(frame.mean())
    centered = frame - mean
    energy = float(np.dot(centered, centered))
    if energy <= 0:
        return None

    ac = _autocorr_linear(centered, max_lag)
    lags = np.arange(min_lag, max_lag + 1)
    if lags.size < 3:
        return None
    n_overlap = frame_len - lags  # samples actually summed at each lag
    corr = (ac[lags] / energy) * (frame_len / n_overlap)

    max_corr = float(corr.max())
    if max_corr < VOICED_THRESHOLD:
        return None

    accept = max_corr * 0.9
    best_idx = -1
    for i in range(1, corr.size - 1):
        if corr[i] >= accept and corr[i] >= corr[i - 1] and corr[i] >= corr[i + 1]:
            best_idx = i
            break
    if best_idx < 0:
        return None

    y0, y1, y2 = corr[best_idx - 1], corr[best_idx], corr[best_idx + 1]
    denom = 2.0 * (2.0 * y1 - y0 - y2)
    offset = (y2 - y0) / denom if denom != 0 else 0.0
    offset = max(-0.5, min(0.5, offset))
    lag = min_lag + best_idx + offset
    if lag <= 0:
        return None
    return rate / lag


def _search_band(ref_f0: Optional[float], octave_restrict: Optional[float] = None) -> tuple[float, float]:
    """Search band for autocorrelation: unrestricted [F0_MIN_HZ, F0_MAX_HZ] by default, or restricted
    to +/- octave_restrict octaves around ref_f0 if both ref_f0 and octave_restrict are provided.

    Args:
        ref_f0: Reference F0 in Hz; ignored if octave_restrict is None.
        octave_restrict: If None (default), search full [F0_MIN_HZ, F0_MAX_HZ]. If a float,
            restrict to +/- that many octaves around ref_f0, clipped to [F0_MIN_HZ, F0_MAX_HZ].
    """
    if octave_restrict is not None and ref_f0 is not None and ref_f0 > 0:
        # +/- octave_restrict octaves in Hz: octaves -> multiply/divide by 2^octave_restrict
        factor = 2.0 ** octave_restrict
        lo = max(F0_MIN_HZ, ref_f0 / factor)
        hi = min(F0_MAX_HZ, ref_f0 * factor)
        if lo < hi:
            return lo, hi
    return F0_MIN_HZ, F0_MAX_HZ


def _estimate_window_f0(window: np.ndarray, sample_rate: float, ref_f0: Optional[float], octave_restrict: Optional[float] = None) -> Optional[float]:
    """Raw (pre-median-smoothing) F0 estimate for one PITCH_FRAME_LEN-sample causal window."""
    if window.shape[0] < PITCH_FRAME_LEN:
        return None
    dec, rate_dec = _decimate(window, sample_rate, _DECIMATE_TARGET_HZ)

    f_lo, f_hi = _search_band(ref_f0, octave_restrict)
    min_lag = max(2, int(rate_dec // f_hi))
    max_lag = min(dec.shape[0] - 1, int(rate_dec // f_lo))
    if max_lag <= min_lag:
        return None

    f0 = _frame_f0(dec, rate_dec, min_lag, max_lag)
    if f0 is None:
        return None
    if f0 < F0_MIN_HZ or f0 > F0_MAX_HZ:
        return None
    return f0


def _semitone_to_color_pos(semitone: float, lo: float, hi: float) -> float:
    """0.5 at the reference pitch, 0 at the low (blue) end, 1 at the high (red) end.

    lo/hi are the current (possibly asymmetric) span half-widths in semitones (lo <= 0 <= hi).
    """
    if semitone >= 0:
        denom = hi if hi > 0 else 1e-9
        pos = 0.5 + 0.5 * min(1.0, semitone / denom)
    else:
        denom = -lo if lo < 0 else 1e-9
        pos = 0.5 - 0.5 * min(1.0, (-semitone) / denom)
    return max(0.0, min(1.0, pos))


def median_f0_over_recording(wav: np.ndarray, sample_rate: int, ref_f0: Optional[float] = None, octave_restrict: Optional[float] = None) -> float:
    """Median of the raw (unsmoothed) per-window F0 estimates over one whole recording's
    voiced frames. With ref_f0=None and octave_restrict=None, this is the "unrestricted"
    computation (same as analysis.ts's estimateMedianF0): no outside information used --
    used for calibration and validation baseline. Passing octave_restrict and ref_f0 restricts
    every window's search band to +/- octave_restrict octaves around ref_f0, which is what
    pitch_validate.py's octave-suppression ablation (item 5) toggles on and off.

    Raises ValueError if the recording has no voiced frames at all (e.g. a silence token).
    """
    check_sample_rate(sample_rate)
    wav = _mono(wav)
    frames = features.frame_signal(wav, frame_len=PITCH_FRAME_LEN, hop_len=PITCH_HOP_LEN)
    raw = [_estimate_window_f0(frames[i], config.SAMPLE_RATE, ref_f0, octave_restrict) for i in range(frames.shape[0])]
    voiced = [v for v in raw if v is not None]
    if not voiced:
        raise ValueError("recording has no voiced frames")
    return float(np.median(voiced))


def calibration_ref_f0(wav: np.ndarray, sample_rate: int) -> float:
    """Reference F0 from one 'normal pitch a' calibration recording: the unrestricted-band
    median_f0_over_recording (there is no reference yet to restrict around)."""
    try:
        return median_f0_over_recording(wav, sample_rate, ref_f0=None)
    except ValueError:
        raise ValueError("calibration recording has no voiced frames -- cannot set a pitch reference")


class StreamingPitchTracker:
    """Session-scoped causal F0 tracker. Mirrors StreamingVowelRecognizer's interface shape
    so the exhibition server can drive both trackers off the same audio chunks.

    span_mode:
      "adaptive" (default) -- span starts at +/-DEFAULT_SPAN_SEMITONES around the reference and
        widens (low and high sides independently, since individual ranges are asymmetric)
        whenever an estimate exceeds the current span. Never shrinks within a session. Session
        boundary = since the last reset() or the last (re)calibration (set_pitch_ref/calibrate),
        whichever is more recent -- both start a fresh span because a changed reference point
        invalidates the old span's semitone coordinates.
      "fixed" -- always +/-DEFAULT_SPAN_SEMITONES, never widens.
    Both are exposed (not decided here) because this is an open artistic tradeoff: adaptive
    means everyone eventually uses the full color gradient but the same utterance can map to a
    different color at different points in a session (poor reproducibility); fixed is
    reproducible but gives a narrow-range speaker almost no color variation while saturating a
    wide-range one. See pitch_validate.py and the module docstring for how this is reported, not
    resolved, in code.

    octave_restrict:
      None (default) -- unrestricted search band [F0_MIN_HZ, F0_MAX_HZ]. Measured ablation shows
        0.0% octave-error rate on 704 recording validation set.
      float -- restrict each window's search band to +/- octave_restrict octaves around ref_f0.
        Pass 1.0 to restore the old +/-1-octave behavior, which measured 3.3% octave-error rate.
        Use only if live exhibition conditions warrant octave-error suppression.
    """

    def __init__(self, span_mode: str = "adaptive", octave_restrict: Optional[float] = None):
        if span_mode not in _SPAN_MODES:
            raise ValueError(f"span_mode must be one of {_SPAN_MODES}, got {span_mode!r}")
        self.span_mode = span_mode
        self.octave_restrict = octave_restrict
        self.ref_f0: float | None = None
        self.reset()

    # -- calibration ---------------------------------------------------------------
    def calibrate(self, wav: np.ndarray, sample_rate: int) -> float:
        """One-shot calibration from a full 'normal pitch a' recording. Returns ref_f0 so the
        caller can persist it and reuse via set_pitch_ref on reconnect (mirrors
        StreamingVowelRecognizer.calibrate / set_energy_ref)."""
        ref = calibration_ref_f0(wav, sample_rate)
        self.set_pitch_ref(ref)
        return ref

    def set_pitch_ref(self, f0_hz: float) -> None:
        self.ref_f0 = float(f0_hz)
        self._reset_span()

    # -- session state ---------------------------------------------------------------
    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float64)
        self._window = np.zeros(0, dtype=np.float64)
        self._samples_seen = 0
        self._f0_history: deque[float] = deque(maxlen=MEDIAN_FRAMES)
        self._reset_span()

    def _reset_span(self) -> None:
        self._span_lo = -DEFAULT_SPAN_SEMITONES
        self._span_hi = DEFAULT_SPAN_SEMITONES

    # -- streaming ---------------------------------------------------------------
    def push(self, chunk: np.ndarray) -> list[dict]:
        """chunk: 1-D float samples at config.SAMPLE_RATE, any length. Returns one result dict
        per newly completed 10ms hop (0, 1, or many, depending on chunk length) -- identical
        cadence to StreamingVowelRecognizer.push(). No result is produced until PITCH_FRAME_LEN
        (50ms) of real audio has accumulated; this is a one-time startup gap, not added latency
        on every frame (same convention as the vowel path needing FRAME_LEN before its first
        frame).

        ref_f0 is OPTIONAL (2026-10-26: calibration became optional exhibition-wide, see
        runtime.VowelRuntime). With ref_f0 unset, raw f0_hz is still estimated normally --
        _estimate_window_f0's octave_restrict search-band narrowing is the only thing ref_f0
        feeds, and it is already a no-op whenever octave_restrict is None (the default; see
        _search_band). _to_result already guards the semitone/color-mapping calculation on
        `self.ref_f0` being truthy, so semitones_from_ref/color_pos simply stay None until a
        reference is set via calibrate()/set_pitch_ref() -- no separate guard needed there."""
        chunk = _mono(chunk)
        self._pending = np.concatenate([self._pending, chunk])

        results = []
        while len(self._pending) >= PITCH_HOP_LEN:
            hop = self._pending[:PITCH_HOP_LEN]
            self._pending = self._pending[PITCH_HOP_LEN:]
            self._window = np.concatenate([self._window, hop])
            if self._window.shape[0] > PITCH_FRAME_LEN:
                self._window = self._window[-PITCH_FRAME_LEN:]
            self._samples_seen += hop.shape[0]
            if self._samples_seen >= PITCH_FRAME_LEN:
                results.append(self._process_window())
        return results

    def _process_window(self) -> dict:
        raw_f0 = _estimate_window_f0(self._window, config.SAMPLE_RATE, self.ref_f0, self.octave_restrict)
        voiced = raw_f0 is not None
        if voiced:
            self._f0_history.append(raw_f0)

        f0_smoothed = float(np.median(self._f0_history)) if voiced else None
        return self._to_result(f0_smoothed, voiced)

    def _to_result(self, f0_smoothed: float | None, voiced: bool) -> dict:
        semitone = None
        color_pos = None
        if f0_smoothed is not None and self.ref_f0:
            semitone = 12.0 * math.log2(f0_smoothed / self.ref_f0)
            if self.span_mode == "adaptive":
                if semitone < self._span_lo:
                    self._span_lo = semitone
                if semitone > self._span_hi:
                    self._span_hi = semitone
                lo, hi = self._span_lo, self._span_hi
            else:
                lo, hi = -DEFAULT_SPAN_SEMITONES, DEFAULT_SPAN_SEMITONES
            color_pos = _semitone_to_color_pos(semitone, lo, hi)
        else:
            lo, hi = (self._span_lo, self._span_hi) if self.span_mode == "adaptive" else (
                -DEFAULT_SPAN_SEMITONES,
                DEFAULT_SPAN_SEMITONES,
            )

        return {
            "f0_hz": f0_smoothed,
            "voiced": bool(voiced),
            "semitones_from_ref": semitone,
            "color_pos": color_pos,
            "span": (lo, hi),
        }


def batch_f0(
    wav: np.ndarray,
    ref_f0: float | None,
    span_mode: str = "adaptive",
    octave_restrict: Optional[float] = None,
) -> list[dict]:
    """Whole-utterance pass that must reproduce StreamingPitchTracker.push() frame-for-frame
    (see pitch_validate.py's streaming-vs-batch check, mirroring selftest's streaming/batch
    agreement check for the vowel path).

    Shares the per-window math (_estimate_window_f0 / _frame_f0) with the streaming class but
    gets there via features.frame_signal's vectorized windowing rather than the streaming
    class's incremental ring buffer -- an independent orchestration path over the same core
    estimator, analogous to how batch_proba and StreamingVowelRecognizer._process_frame share
    feature math but not control flow.

    Assumes wav is already at config.SAMPLE_RATE (same convention as streaming.batch_proba,
    which also takes no sample_rate argument).
    """
    if span_mode not in _SPAN_MODES:
        raise ValueError(f"span_mode must be one of {_SPAN_MODES}, got {span_mode!r}")

    wav = _mono(wav)
    frames = features.frame_signal(wav, frame_len=PITCH_FRAME_LEN, hop_len=PITCH_HOP_LEN)
    if frames.shape[0] == 0:
        return []

    history: deque[float] = deque(maxlen=MEDIAN_FRAMES)
    span_lo, span_hi = -DEFAULT_SPAN_SEMITONES, DEFAULT_SPAN_SEMITONES
    results = []
    for i in range(frames.shape[0]):
        raw_f0 = _estimate_window_f0(frames[i], config.SAMPLE_RATE, ref_f0, octave_restrict)
        voiced = raw_f0 is not None
        if voiced:
            history.append(raw_f0)
        f0_smoothed = float(np.median(history)) if voiced else None

        semitone = None
        color_pos = None
        if f0_smoothed is not None and ref_f0:
            semitone = 12.0 * math.log2(f0_smoothed / ref_f0)
            if span_mode == "adaptive":
                if semitone < span_lo:
                    span_lo = semitone
                if semitone > span_hi:
                    span_hi = semitone
                lo, hi = span_lo, span_hi
            else:
                lo, hi = -DEFAULT_SPAN_SEMITONES, DEFAULT_SPAN_SEMITONES
            color_pos = _semitone_to_color_pos(semitone, lo, hi)
        else:
            lo, hi = (span_lo, span_hi) if span_mode == "adaptive" else (
                -DEFAULT_SPAN_SEMITONES,
                DEFAULT_SPAN_SEMITONES,
            )

        results.append(
            {
                "f0_hz": f0_smoothed,
                "voiced": bool(voiced),
                "semitones_from_ref": semitone,
                "color_pos": color_pos,
                "span": (lo, hi),
            }
        )
    return results
