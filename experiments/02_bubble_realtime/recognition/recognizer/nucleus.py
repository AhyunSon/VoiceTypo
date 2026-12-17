"""Per-frame nucleus/silence/transition classification for training recordings.

Each training recording captures one sustained vowel, but includes lead-in/lead-out
silence while the speaker starts and stops phonating (mean file duration 4.51s vs.
mean voiced nucleus 3.50s, per voice_collector's own `trimmedNucleusSec` measurement
in session.json). Labeling every frame of the file with the vowel teaches the model
"quiet frame with this spectral shape = this vowel", which is backwards for an
installation that must emit `sil` on a quiet visitor.

This module classifies each 10ms frame of a recording as one of:
  "nucleus"    -- the sustained voiced portion
  "silence"    -- lead-in/lead-out silence (safe to relabel as `sil` for training)
  "transition" -- onset/offset ramp between the two (ambiguous; excluded from training)

Approach mirrors ../voice_collector/src/audio/analysis.ts `analyze()` in spirit: find
the *longest contiguous run* of loud-enough frames rather than simply trimming from the
first/last frame above threshold (robust to a stray cough or breath noise at the edges)
and rather than summing all above-threshold frames (robust to a brief mid-utterance dip).
It differs in two mechanical ways, both noted in the task:
  - frames are this project's own 25ms/10ms MFCC frames (features.frame_signal), not a
    separate 20ms envelope, so the mask lines up 1:1 with the feature rows in
    pipeline.SpeakerFeatures.tokens_feats.
  - the level/threshold is relative-dB off a percentile reference rather than a linear
    ratio off the single loudest frame, which is more robust to one outlier-loud frame
    (e.g. a plosive onset) setting the reference.
"""
from __future__ import annotations

import numpy as np

from . import config, features

_EPS = 1e-10

# Reference level: 95th percentile of this recording's own frame dB. Robust to a small
# number of unusually loud frames (e.g. a plosive onset) that would skew a plain max.
REF_PERCENTILE = 95.0

# nucleus = frames in the longest contiguous run with dB >= ref - NUCLEUS_REL_DB
NUCLEUS_REL_DB = 10.0

# silence = frames with dB < ref - SILENCE_REL_DB (everything else is "transition")
SILENCE_REL_DB = 25.0

# Guard: if the longest above-nucleus-threshold run is shorter than this, the recording
# is treated as having no detectable silence padding (high-noise-floor speaker case --
# e.g. spk_1, where ~0.2% of frames fall 25dB below the recording's own 95th-percentile
# frame, so "silence" is essentially undetectable) and every frame is labeled "nucleus".
# This guarantees label_policy="nucleus" never produces zero training frames for a
# recording, degrading gracefully to the "whole file is nucleus" behavior instead.
MIN_NUCLEUS_SEC = 0.3
_MIN_NUCLEUS_FRAMES = max(1, round(MIN_NUCLEUS_SEC * 1000.0 / config.HOP_MS))


def _longest_run(mask: np.ndarray) -> tuple[int, int]:
    """(start_index, length) of the longest contiguous True run in a 1-D bool array.
    Returns (0, 0) if mask has no True entries."""
    best_start = best_len = 0
    run_start = run_len = 0
    for i, v in enumerate(mask):
        if v:
            if run_len == 0:
                run_start = i
            run_len += 1
            if run_len > best_len:
                best_len = run_len
                best_start = run_start
        else:
            run_len = 0
    return best_start, best_len


def classify_frames(wav: np.ndarray) -> np.ndarray:
    """Classify every 10ms frame of `wav` as 'nucleus' / 'silence' / 'transition'.

    Framing matches features.frame_signal(wav) exactly (same FRAME_LEN/HOP_LEN), so the
    returned array aligns 1:1 with features.extract_frame_features(wav, ...)['feat'] and
    therefore with the (Token, feat) rows stacked in pipeline.SpeakerFeatures.

    Returns a '<U10' string array of length 0 if the recording is too short to frame at
    all (frame_signal already returns zero frames in that case).
    """
    frames = features.frame_signal(wav)
    n = frames.shape[0]
    if n == 0:
        return np.zeros((0,), dtype="<U10")

    rms = features.frame_rms(frames)
    db = 20.0 * np.log10(np.maximum(rms, _EPS))
    ref = float(np.percentile(db, REF_PERCENTILE))

    above_nucleus = db >= (ref - NUCLEUS_REL_DB)
    start, length = _longest_run(above_nucleus)

    if length < _MIN_NUCLEUS_FRAMES:
        # Fallback: no clean nucleus run found (or recording too short) -> whole
        # recording is nucleus. Never silently produce zero/empty training frames.
        return np.full(n, "nucleus", dtype="<U10")

    labels = np.full(n, "transition", dtype="<U10")
    below_silence = db < (ref - SILENCE_REL_DB)
    labels[below_silence] = "silence"
    labels[start : start + length] = "nucleus"  # no overlap with below_silence by construction
    return labels
