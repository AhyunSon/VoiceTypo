"""Constants shared by feature extraction, training, and streaming inference.

Any value here that affects the feature vector must match exactly between
train.py and streaming.py / batch_proba, or the model-load guard in model.py
will refuse to load (see VowelModel.load).
"""

SAMPLE_RATE = 48000  # Hz. Must stay 48000 — 44.1kHz input must be rejected, not resampled.

FRAME_MS = 25.0
HOP_MS = 10.0
FRAME_LEN = round(SAMPLE_RATE * FRAME_MS / 1000)  # 1200 samples @ 48kHz
HOP_LEN = round(SAMPLE_RATE * HOP_MS / 1000)       # 480 samples @ 48kHz

N_MELS = 40
MEL_FMIN = 50.0
MEL_FMAX = 8000.0
N_MFCC = 12  # c1..c12 (c0 / absolute energy excluded — energy is handled separately as a relative channel)

# Causal smoothing applied to the frame-level feature stream (no lookahead, for 0 streaming latency).
SMOOTH_MS = 110.0
SMOOTH_FRAMES = round(SMOOTH_MS / HOP_MS)  # 11 frames

# Stability window used to average posteriors for stable_conf.
STABLE_MS = 200.0
STABLE_FRAMES = round(STABLE_MS / HOP_MS)  # 20 frames
CONFIDENT_THRESHOLD = 0.6

VOWELS_V7 = ["a", "e", "eo", "eu", "i", "o", "u"]
VOWELS_V5 = ["a", "e", "i", "o", "u"]
SILENCE_LABEL = "sil"

PITCHES = ["N", "H", "L"]
CALIBRATION_PITCH = "N"
CALIBRATION_VOWEL = "a"  # "보통 높이 아" — used for energy-reference calibration only, excluded from eval sets.
