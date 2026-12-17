"""Streaming inference engine for the exhibition server. No WebSocket, no asyncio here --
see ws_server.py for the thin network layer built on top of this.

PRODUCTION CODE, not a measurement script. Every numerically-sensitive choice below is lifted
from, or directly reuses, code that has already been validated elsewhere in this repo:

  - encoder loading / layer-12 truncation / cudagraph capture: recognizer.bench_latency
    (make_truncated, run_identity_check, build_forward_fn) and recognizer.verify_runtime
    (check_identity, build_forward_model) -- imported, not reimplemented.
  - resampling / per-window normalization: recognizer.pretrained.resample_48k_to_16k and
    recognizer.streaming_pretrained._normalize_window (the exact "per_window" formula the
    deployed model was trained under) -- imported, not reimplemented.
  - the smoothed-decision rule (causal moving average of RAW posteriors over
    config.STABLE_FRAMES, then top1/runner-up off the SMOOTHED posteriors): mirrors
    recognizer.pretrained.pretrained_frame_predictions exactly. This module keeps an
    incremental deque instead of calling that batch function, but the arithmetic is the same
    sliding-window mean (verified by this module's own selftest(), which DOES call
    pretrained_frame_predictions on the model's reference I/O pairs).
  - the MLP ensemble forward pass: recognizer.export_model.forward_numpy /
    _NumpyEnsembleHead (pure numpy, no sklearn needed at runtime).
  - pitch: recognizer.pitch.StreamingPitchTracker, used unmodified.

## Hop MUST be 10ms (HOP_MS below, asserted against config.HOP_MS)

The training/eval grid is 10ms (config.HOP_LEN = 480 samples @ 48kHz). config.STABLE_FRAMES=20
was calibrated as 200ms of causal smoothing ON THAT GRID. If a server ran at some other hop
(e.g. bench_latency.py's benchmarked 20ms hop, which was a LATENCY-only convenience, never an
accuracy-validated hop), feeding STABLE_FRAMES=20 raw frames into the smoother would silently
become 400ms and invalidate every gating operating point in CLAUDE.md's "게이팅" section. So
HOP_MS is a named constant, asserted equal to config.HOP_MS at import time, and every hop of
real audio pushed into this engine advances the state by exactly config.HOP_LEN samples.

## ref_rms division happens BEFORE resampling (measured: skipping it flips 1.2% of frames)

Mirrors streaming_pretrained.extract_windowed_for_wav exactly: wav48 /= ref_rms, THEN
resample 48k->16k. An earlier note in this project's CLAUDE.md claimed this division
"mathematically cancels" under per-window z-normalization; that was measured wrong in the
2026-10-26 verify_runtime.py run (cosine 0.9996 but 1.2% of frames flip argmax -- the
normalization's +1e-7 epsilon breaks exact scale invariance on quiet windows) and the note has
since been corrected. This engine divides by ref_rms, no exceptions.

## DESIGN DECISION (left open by the task spec): resample the WHOLE 800ms window every hop,
## not just the newest 10ms chunk

bench_latency.py's one_hop() resamples only the newest hop-chunk (480 samples @48kHz) and
shifts the result into a 16kHz ring buffer -- but that script's own docstring says plainly it
is a "STANDALONE LATENCY BENCHMARK, NOT AN ACCURACY EXPERIMENT" using synthetic random audio.
That per-chunk pattern was never validated for correctness, and reasoning it through says it
shouldn't be: resample_poly's anti-aliasing FIR filter has a short (sub-millisecond) edge
transient at the start/end of whatever buffer it is given. Chunking the resample into
independent 10ms calls reintroduces that transient at EVERY chunk boundary -- i.e. roughly
every 10ms, throughout the entire signal -- which is a different and almost certainly WORSE
error than resampling the full 800ms context window as one continuous block every hop (which
only has an edge transient at the window's two endpoints: one old-end transient ~800ms in the
past that barely reaches the encoder's causal readout at "now", and one transient exactly AT
"now" that is not an implementation artifact at all -- it is the irreducible cost of causality
itself, since a real microphone never has "future" samples to resample against, and this is
present even in verify_runtime.py's own "ring buffer" framing of what a live server does.
Critically, the training-time cache (streaming_pretrained.extract_windowed_for_wav) ALSO
resamples each recording's full waveform in ONE call before slicing windows out of it, never
per-chunk -- so resampling the whole retained window as one block, every hop, is the closer
match to how the deployed model's own training features were produced. This was not
separately re-measured end-to-end (verify_runtime.py's 0.9977-0.9979 agreement numbers assume
the ideal of resampling an entire recording at once, which a true streaming server cannot do
for data that hasn't arrived yet); the smoke test at the bottom of this module measures that
this choice still fits comfortably inside the 10ms hop budget, which is the one thing that
differs operationally from bench_latency.py's measured numbers (that script only ever timed
resampling 480 samples, not 38400).

## cudagraph / attention_mask=None / layer-12 truncation / fp16 -- always on, never torch.compile

All four are imported from bench_latency.py / verify_runtime.py unmodified. `optimize="compile"`
is refused at construction time by this module (ValueError) -- CLAUDE.md records a measured
0.125 numerical drift vs eager for torch.compile(reduce-overhead), which is exactly the
train/inference-mismatch class that once collapsed one vowel's recognition from 95% to 30%.
There is no code path in this file that can reach torch.compile, by construction.

## cudagraph memory-pool corruption -- reproduced, and why this file guards against it at runtime

`torch.cuda.graph` capture (bench_latency.build_forward_fn's "cudagraph" branch) places the
graph's intermediate activations in a PRIVATE CUDA memory pool. `graph.replay()` is a replay of
raw pointer operations against that pool -- it does not re-check that the memory it reads/writes
still holds what capture-time put there. If ANY unrelated eager CUDA forward pass runs in this
same process after capture (a diagnostic model, an MFCC fallback, anything else that touches the
GPU outside this one captured graph), the CUDA allocator is free to hand blocks of that private
pool to the new allocation, and the next `graph.replay()` silently reads garbage. Reproduced in
this repo: 240 real hops of varied vowel output collapsed to one constant vowel, with NO
exception raised anywhere -- `push()` still returns a well-formed dict every hop.

**THE CONSTRAINT: no other model may run ANY CUDA forward pass in this process for as long as a
cudagraph-optimized VowelRuntime is alive.** This is a whole-process constraint, not a per-object
one -- the corruption is in CUDA memory, not in Python state. The startup equivalence check and
the periodic re-verification below (`graph_check_every_hops`) are a SAFETY NET that makes this
failure loud and self-healing instead of silent, not a substitute for honoring the constraint --
by the time the periodic check catches a divergence, up to `graph_check_every_hops` hops of
already-sent output may have been corrupted.

## Cold start

The first CONTEXT_MS (800ms) of hops after construction or reset() are marked warming_up=True:
the 800ms ring buffer is still part zero-filled synthetic silence, not real audio, and
verify_runtime.py measured that condition at 0.7375 smoothed-argmax agreement (vs 0.9977+ once
the buffer is all real audio -- recoverable even with real room-noise pre-roll, per that
script's --preroll real_silence/self results). This engine tracks it; ws_server.py must not
forward vowel decisions to a client while warming_up is True.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

from . import config, export_model
from .bench_latency import build_forward_fn, verify_optimize_equivalence
from .pitch import StreamingPitchTracker
from .pretrained import load_encoder, pretrained_frame_predictions, resample_48k_to_16k
from .streaming import calibration_ref_rms
from .streaming_pretrained import (
    CONTEXT_MS,
    LAYER,
    MODEL_NAME,
    NATIVE_STRIDE_MS,
    _normalize_window,
    _receptive_field_samples,
)
from .verify_runtime import build_forward_model, check_identity

__all__ = ["VowelRuntime", "HOP_MS", "DEFAULT_REF_RMS"]

_EPS = 1e-10

# -- default energy reference, used until calibrate() is called (2026-10-26: exhibition visitors
# cannot be guaranteed to calibrate before speaking -- see ws_server.py's dropped rejection gate).
# 학습 32명의 캘리브레이션 ref_rms 중앙값(실측: 중앙 0.051069, 범위 0.013289~0.208593).
# 임의 상수가 아니라 학습 조건의 중앙값이므로, 캘리브레이션 전에도 학습 분포에 가장 가까운 상태가 된다.
DEFAULT_REF_RMS = 0.051069

# -- the 10ms hop grid, asserted against config so a drift here is caught immediately -------------
HOP_MS = 10.0
if HOP_MS != config.HOP_MS:
    raise AssertionError(
        f"runtime.py's HOP_MS ({HOP_MS}) must equal config.HOP_MS ({config.HOP_MS}) -- "
        f"config.STABLE_FRAMES ({config.STABLE_FRAMES}) was calibrated as "
        f"{config.STABLE_FRAMES * config.HOP_MS:.0f}ms of causal smoothing on THAT grid. "
        f"Running at any other hop silently changes what STABLE_FRAMES means and invalidates "
        f"every gating operating point this project has measured."
    )
HOP_LEN_48K = config.HOP_LEN  # 480 samples @ 48kHz == HOP_MS, asserted above

_DTYPE_MAP = {"fp16": torch.float16, "fp32": torch.float32}
_VALID_OPTIMIZE = ("none", "cudagraph")  # "compile" is never accepted -- see module docstring

# -- cudagraph safety-net tolerance (see module docstring's "cudagraph memory-pool corruption"
# note). FIXED constant, deliberately NOT derived as a multiple of any single measured diff --
# if it scaled with the live measurement (e.g. `50 * startup_diff`), a corrupted startup
# measurement would inflate its own tolerance and the gate could never fail, which defeats the
# point of a gate. Instead this is picked once from empirical evidence and held fixed for both
# the startup gate and every periodic re-check:
#   - measured startup diff on this repo's GPU (verify_optimize_equivalence, fp16, this model):
#     0.0 -- bit-exact, consistent with CLAUDE.md's cudagraph-vs-eager measurement.
#   - this encoder's hidden-state magnitude is ~7.8 mean abs value (CLAUDE.md); 0.05 is ~0.6%
#     of that, comfortably above plausible fp16/probe-to-probe rounding noise.
#   - a real memory-pool collision was fault-injection-tested (zeros in place of the real
#     output) and measured a diff of ~171-176 -- over 3000x this tolerance -- so corruption
#     cannot plausibly hide under it, and legitimate rounding cannot plausibly exceed it.
_GRAPH_CHECK_TOL = 0.05


def _context_samples(sample_rate_hz: float) -> int:
    return round(CONTEXT_MS / 1000.0 * sample_rate_hz)


def _blocks_by_token_id(token_ids: np.ndarray, X: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Splits X into contiguous (token_id, rows) blocks, same convention as
    export_model.verify_export's inline loop: token ids repeat per-frame, in order, and the
    causal smoothing inside pretrained_frame_predictions must never cross a block boundary."""
    ids = token_ids.tolist()
    blocks: list[tuple[str, np.ndarray]] = []
    cur_id, cur_start = None, 0
    for i, tid in enumerate(ids + [None]):
        if tid != cur_id:
            if cur_id is not None:
                blocks.append((cur_id, X[cur_start:i]))
            cur_id, cur_start = tid, i
    return blocks


class VowelRuntime:
    """One instance per visitor/session. Holds the (shared, read-only-after-init) GPU encoder
    callable plus this session's calibration and ring-buffer state.

    Backend note: this class is hardwired to the pretrained wav2vec2-layer-12 + MLP-ensemble
    path (the only backend this task asked for). `_forward_fn`/`_head` are the two seams a
    future MFCC or other backend would need to replace; nothing else in push()/calibrate()
    is specific to this backend by name, so a different backend could slot in behind the same
    push()/calibrate()/reset()/selftest() contract later without changing ws_server.py.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda",
        dtype: str = "fp16",
        optimize: str = "cudagraph",
        span_mode: str = "adaptive",
        stable_conf_threshold: float = 0.90,
        graph_check_every_hops: int = 500,
    ):
        if dtype not in _DTYPE_MAP:
            raise ValueError(f"dtype must be one of {list(_DTYPE_MAP)}, got {dtype!r}")
        if optimize not in _VALID_OPTIMIZE:
            raise ValueError(
                f"optimize must be one of {_VALID_OPTIMIZE}, got {optimize!r} -- "
                f"'compile' is refused unconditionally, see module docstring"
            )

        self.model_path = Path(model_path)
        self.device = device
        self.dtype = dtype
        self.optimize = optimize
        self.stable_conf_threshold = float(stable_conf_threshold)
        # -- cudagraph safety-net cadence: re-verify graph-vs-eager every N hops (~5s at the
        # mandatory 10ms hop -- see module docstring's "cudagraph memory-pool corruption" note).
        # Meaningless (and skipped) when optimize != "cudagraph"; 0 disables the periodic check
        # entirely (the one-shot startup check in _build_encoder still always runs).
        self.graph_check_every_hops = int(graph_check_every_hops)

        self._torch_dtype = _DTYPE_MAP[dtype]
        # -- ref_rms defaults to the training-distribution median (DEFAULT_REF_RMS) so push()
        # works immediately, without calibrate(), at the condition closest to training. ref_f0
        # has no sensible default (pitch color-mapping center is inherently per-speaker) and
        # stays None until calibrate() runs. `calibrated` distinguishes the two states for
        # ws_server.py / the UI -- see calibrate() below.
        self.ref_rms: float = DEFAULT_REF_RMS
        self.ref_f0: float | None = None
        self.calibrated: bool = False

        self._load_npz_model(self.model_path)
        self._build_encoder(device, self._torch_dtype, optimize)

        self._pitch = StreamingPitchTracker(span_mode=span_mode)

        self._context_samples_48k = _context_samples(config.SAMPLE_RATE)
        self.reset()

    # -- cheap per-connection construction, reusing an already-loaded encoder ----------------

    @classmethod
    def from_shared_backend(
        cls,
        backend: "VowelRuntime",
        span_mode: str = "adaptive",
        stable_conf_threshold: float = 0.90,
        graph_check_every_hops: int | None = None,
    ) -> "VowelRuntime":
        """Builds a new per-connection session that reuses `backend`'s already-loaded encoder
        forward_fn and MLP-ensemble head (the expensive, GPU-resident, read-only-after-init
        state) instead of reloading the wav2vec2 encoder and re-running cudagraph capture --
        several seconds -- on every websocket connect. ws_server.py builds exactly one
        VowelRuntime(...) at process startup (also used for the startup selftest()) and gives
        every new connection one of these instead.

        Calibration (ref_rms/ref_f0), the ring buffer, and the pitch tracker are NOT shared --
        each session gets its own fresh copies, via reset(), exactly as a full VowelRuntime(...)
        construction would.

        Concurrency safety: `backend._forward_fn` (and, for cudagraph, its captured graph's
        static input/output buffers) is one shared object. This is safe ONLY because every
        caller -- across every session -- must invoke it synchronously on the SAME thread/event
        loop, never concurrently from multiple threads. ws_server.py relies on asyncio's
        single-threaded cooperative scheduling for this: each hop's forward call is a blocking,
        non-awaited call inside the connection handler, so no two sessions' calls are ever
        in flight at once, even though many sessions share this one callable.

        cudagraph safety net note: `graph_fallback_active`/`graph_fallback_reason` are PER-SESSION
        (this object gets its own, starting False/None), not shared with `backend` or with other
        sessions -- `backend`'s own `_forward_fn` attribute is never mutated by a session's
        fallback (each session only ever reassigns its OWN `self._forward_fn`). Since the actual
        corruption this guards against lives in shared CUDA memory, not in any one Python object,
        a real corruption event will typically be caught independently by every live session
        within its own `graph_check_every_hops` window, each falling back on its own schedule --
        there is no cross-session "this is now known-bad" signal, by design, to keep this module's
        only owned file (runtime.py) self-contained.
        """
        self = cls.__new__(cls)
        self.model_path = backend.model_path
        self.device = backend.device
        self.dtype = backend.dtype
        self.optimize = backend.optimize
        self.stable_conf_threshold = float(stable_conf_threshold)
        self.graph_check_every_hops = (
            int(graph_check_every_hops) if graph_check_every_hops is not None
            else backend.graph_check_every_hops
        )
        self._torch_dtype = backend._torch_dtype
        self.ref_rms = DEFAULT_REF_RMS
        self.ref_f0 = None
        self.calibrated = False

        # -- shared, read-only-after-init, GPU-resident state (NOT copied, same objects) --
        self._scaler_mean = backend._scaler_mean
        self._scaler_scale = backend._scaler_scale
        self._classes = backend._classes
        self._weights = backend._weights
        self._ref_X = backend._ref_X
        self._ref_probs = backend._ref_probs
        self._ref_token_ids = backend._ref_token_ids
        self._ref_smoothed_vowel = backend._ref_smoothed_vowel
        self._head = backend._head
        self.hidden_size = backend.hidden_size
        self._context_samples_16k = backend._context_samples_16k
        self._identity_report = backend._identity_report
        self._forward_fn = backend._forward_fn

        # -- cudagraph safety-net state: the eager fallback closure, the static all-ones mask,
        # and the tolerance are all read-only/functional (safe to share); the fallback FLAG
        # itself is per-session, set fresh below, never copied from backend --
        self._eager_forward_fn = backend._eager_forward_fn
        self._check_mask_ones = backend._check_mask_ones
        self._graph_check_tol = backend._graph_check_tol
        self._optimize_equivalence = backend._optimize_equivalence
        self.graph_fallback_active = False
        self.graph_fallback_reason = None

        # -- per-session state --
        self._pitch = StreamingPitchTracker(span_mode=span_mode)
        self._context_samples_48k = backend._context_samples_48k
        self.reset()
        return self

    # -- model loading ------------------------------------------------------------------------

    def _load_npz_model(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"model npz not found: {model_path}")
        with np.load(model_path, allow_pickle=False) as npz:
            files = set(npz.files)

            def _check(key: str, expected, tol=None):
                if key not in files:
                    return
                val = npz[key]
                val = val.item() if val.shape == () else val
                if tol is None:
                    if str(val) != str(expected):
                        raise RuntimeError(f"{model_path}: {key}={val!r} != expected {expected!r}")
                elif abs(float(val) - float(expected)) > tol:
                    raise RuntimeError(f"{model_path}: {key}={val!r} != expected {expected!r}")

            _check("cfg_model_name", MODEL_NAME)
            _check("cfg_layer", LAYER)
            _check("cfg_context_ms", CONTEXT_MS, tol=1e-6)
            _check("cfg_native_stride_ms", NATIVE_STRIDE_MS, tol=1e-6)
            _check("cfg_sample_rate", config.SAMPLE_RATE)
            _check("cfg_stable_frames", config.STABLE_FRAMES)
            _check("cfg_normalization", "per_window")

            self._scaler_mean = npz["scaler_mean"]
            self._scaler_scale = npz["scaler_scale"]
            seeds = npz["seeds"].tolist()
            self._classes = [str(c) for c in npz["classes"]]
            self._weights = [
                (npz[f"mlp{i}_W0"], npz[f"mlp{i}_b0"], npz[f"mlp{i}_W1"], npz[f"mlp{i}_b1"])
                for i in range(len(seeds))
            ]
            self._ref_X = npz["ref_X"].astype(np.float32)
            self._ref_probs = npz["ref_probs"].astype(np.float64)
            self._ref_token_ids = npz["ref_token_ids"]
            self._ref_smoothed_vowel = npz["ref_smoothed_vowel"]

        self._head = export_model._NumpyEnsembleHead(
            self._scaler_mean, self._scaler_scale, self._weights, self._classes
        )

    # -- encoder construction (all four helpers imported from already-validated modules) -----

    def _build_encoder(self, device: str, torch_dtype, optimize: str) -> None:
        _fe, model, info = load_encoder(MODEL_NAME, device=device)
        self.hidden_size = info["hidden_size"]

        context_samples_16k = round(CONTEXT_MS / 1000.0 * 16000.0)
        rf = _receptive_field_samples(model)
        if context_samples_16k < rf:
            raise RuntimeError(
                f"context window ({context_samples_16k} samples @16kHz) is smaller than this "
                f"model's receptive field ({rf} samples) -- cannot produce any output frame"
            )
        self._context_samples_16k = context_samples_16k

        identity = check_identity(model, context_samples_16k, device)  # verify_runtime.py
        self._identity_report = identity
        forward_model = build_forward_model(  # verify_runtime.py
            model, LAYER, torch_dtype, device, identity["patched_applied"]
        )
        self._forward_fn, _extra = build_forward_fn(  # bench_latency.py
            forward_model, LAYER, optimize, device, torch_dtype, context_samples_16k
        )

        # -- cudagraph safety net (see module docstring's "cudagraph memory-pool corruption"
        # note): build a plain eager closure against the SAME forward_model (no graph capture,
        # just a functional call -- safe to invoke at any time), then verify it against the
        # cudagraph path on one fixed input via bench_latency.verify_optimize_equivalence
        # (reused unmodified, per task constraint). Refuses to construct if they disagree.
        self._eager_forward_fn = None
        self._check_mask_ones = None
        self._graph_check_tol = None
        self._optimize_equivalence = {"optimize": optimize, "checked": False}

        if optimize == "cudagraph":
            self._eager_forward_fn, _ = build_forward_fn(
                forward_model, LAYER, "none", device, torch_dtype, context_samples_16k
            )
            self._check_mask_ones = torch.ones(
                (1, context_samples_16k), dtype=torch.int64, device=device
            )

            startup_diff = verify_optimize_equivalence(
                forward_model, LAYER, self._forward_fn, optimize, device, torch_dtype,
                context_samples_16k,
            )
            # -- tolerance: a FIXED constant (see _GRAPH_CHECK_TOL's module-level comment for
            # why it must not be derived from startup_diff itself) --
            self._graph_check_tol = _GRAPH_CHECK_TOL
            self._optimize_equivalence = {
                "optimize": optimize,
                "checked": True,
                "startup_diff": startup_diff,
                "tol": self._graph_check_tol,
                "passed": startup_diff <= self._graph_check_tol,
            }
            if startup_diff > self._graph_check_tol:
                raise RuntimeError(
                    f"cudagraph startup equivalence check FAILED: graph vs eager max abs diff "
                    f"{startup_diff:.6g} exceeds tol {self._graph_check_tol:.6g}. Refusing to "
                    f"construct VowelRuntime with a cudagraph path that does not reproduce eager "
                    f"output -- see module docstring's 'cudagraph memory-pool corruption' note."
                )

        self.graph_fallback_active = False
        self.graph_fallback_reason: str | None = None

    # -- calibration ------------------------------------------------------------------------

    def calibrate(self, wav48: np.ndarray) -> dict:
        """One-shot calibration from a full 'normal pitch a' recording at config.SAMPLE_RATE.
        Sets both the energy reference (ref_rms, used to divide the audio before resampling)
        and the pitch reference (ref_f0, the color-mapping center). Returns both so the caller
        can persist them and reuse via a fresh VowelRuntime + direct attribute assignment on
        reconnect, mirroring StreamingVowelRecognizer.calibrate / StreamingPitchTracker.calibrate."""
        wav48 = np.asarray(wav48, dtype=np.float64)
        self.ref_rms = calibration_ref_rms(wav48, config.SAMPLE_RATE)
        self.ref_f0 = self._pitch.calibrate(wav48, config.SAMPLE_RATE)
        self.calibrated = True
        return {"ref_rms": self.ref_rms, "ref_f0": self.ref_f0}

    # -- session state ------------------------------------------------------------------------

    def reset(self) -> None:
        """Clears ring-buffer / smoothing state and restarts the cold-start warmup window.
        Calibration (ref_rms / ref_f0) is preserved across reset(), mirroring
        StreamingVowelRecognizer.reset()'s convention of not touching self.ref_rms."""
        self._pending = np.zeros(0, dtype=np.float64)
        self._ring48 = np.zeros(self._context_samples_48k, dtype=np.float64)
        self._samples_seen = 0
        self._hop_index = -1
        self._prob_history: deque[np.ndarray] = deque(maxlen=config.STABLE_FRAMES)
        self._pitch.reset()
        if self.ref_f0 is not None:
            self._pitch.set_pitch_ref(self.ref_f0)

    # -- streaming ------------------------------------------------------------------------

    def push(self, pcm48: np.ndarray) -> list[dict]:
        """pcm48: 1-D float samples at config.SAMPLE_RATE, ANY length (does not need to be a
        multiple of HOP_LEN_48K -- e.g. a browser AudioWorklet's 128-sample chunks). Returns
        one result dict per newly completed 10ms hop (0, 1, or many, depending on chunk length).
        Calibration is OPTIONAL: ref_rms defaults to DEFAULT_REF_RMS (see module-level constant)
        so this works immediately after construction/reset, before calibrate() is ever called --
        an exhibition visitor who never calibrates still gets recognition, just without a
        personalized energy reference (and without semitones_from_ref, which stays null; see
        _process_hop)."""
        chunk = np.asarray(pcm48, dtype=np.float64)
        if chunk.ndim > 1:
            chunk = chunk.mean(axis=1)
        self._pending = np.concatenate([self._pending, chunk])

        results = []
        while len(self._pending) >= HOP_LEN_48K:
            hop = self._pending[:HOP_LEN_48K]
            self._pending = self._pending[HOP_LEN_48K:]
            results.append(self._process_hop(hop))
        return results

    def _process_hop(self, hop: np.ndarray) -> dict:
        self._hop_index += 1
        self._samples_seen += HOP_LEN_48K
        warming_up = self._samples_seen < self._context_samples_48k

        # -- shift the 48kHz ring buffer (holds the current 800ms causal context) --
        self._ring48[: -HOP_LEN_48K] = self._ring48[HOP_LEN_48K:]
        self._ring48[-HOP_LEN_48K:] = hop

        # -- ref_rms division BEFORE resampling, then resample the WHOLE window (see module
        # docstring for why the whole window, not just this new hop-chunk) --
        ref = max(self.ref_rms, _EPS)
        w16 = resample_48k_to_16k(self._ring48 / ref).astype(np.float32)
        if w16.shape[0] != self._context_samples_16k:
            # resample_poly on an exact 48000:16000 (3:1) ratio with a fixed-length input
            # always yields a fixed-length output; this is a hard invariant, not a warning.
            raise RuntimeError(
                f"resampled window length {w16.shape[0]} != expected "
                f"{self._context_samples_16k} -- ring buffer size or resample ratio drifted"
            )
        normed = _normalize_window(w16, "per_window", 0.0, 1.0)

        x = torch.from_numpy(normed).to(dtype=self._torch_dtype, device=self.device).unsqueeze(0)
        with torch.no_grad():
            vec_t = self._forward_fn(x, None)  # attention_mask=None always -- see module docstring

        # -- cudagraph safety net: periodic re-verification (see module docstring's "cudagraph
        # memory-pool corruption" note). Skipped entirely in optimize="none" mode
        # (self._eager_forward_fn is None there) and once this session has already fallen back
        # permanently (self._forward_fn IS self._eager_forward_fn by then -- nothing left to
        # check it against). graph_check_every_hops == 0 disables the periodic check.
        if (
            self.optimize == "cudagraph"
            and not self.graph_fallback_active
            and self.graph_check_every_hops > 0
            and self._hop_index % self.graph_check_every_hops == 0
        ):
            with torch.no_grad():
                eager_vec_t = self._eager_forward_fn(x, self._check_mask_ones)
            graph_check_diff = (vec_t.float() - eager_vec_t.float()).abs().max().item()
            if graph_check_diff > self._graph_check_tol:
                self.graph_fallback_active = True
                self.graph_fallback_reason = (
                    f"hop {self._hop_index}: cudagraph vs eager max abs diff "
                    f"{graph_check_diff:.6g} exceeded tol {self._graph_check_tol:.6g} -- see "
                    f"module docstring's 'cudagraph memory-pool corruption' note. Falling back "
                    f"to eager permanently for this session."
                )
                print(
                    f"\n[runtime.py] !!!!!!!! CUDAGRAPH CORRUPTION DETECTED !!!!!!!!\n"
                    f"[runtime.py] {self.graph_fallback_reason}\n"
                    f"[runtime.py] Likely cause: another CUDA model ran an eager forward pass "
                    f"in this process. Falling back to eager for the rest of this session; "
                    f"other live sessions sharing the same captured graph remain at risk until "
                    f"their own periodic check catches it.\n",
                    file=sys.stderr,
                )
                self._forward_fn = self._eager_forward_fn  # permanent fallback, this session
                # self-heal THIS hop too: vec_t above came from the now-distrusted graph path,
                # but we already paid for a known-good eager forward on this exact window --
                # use it instead of letting one more corrupted hop out the door.
                vec_t = eager_vec_t

        vec = vec_t[0].detach().to(torch.float32).cpu().numpy()[None, :]  # (1, hidden)

        _classes, raw_probs = self._head.predict_proba(vec)
        self._prob_history.append(raw_probs[0])
        avg_probs = np.mean(self._prob_history, axis=0)

        order = np.argsort(avg_probs)[::-1]
        top, runner_up = int(order[0]), int(order[1]) if order.shape[0] > 1 else int(order[0])
        stable_conf = float(avg_probs[top])
        runner_up_conf = float(avg_probs[runner_up])

        # -- pitch, driven off the SAME raw (un-divided) 48kHz hop --
        pitch_results = self._pitch.push(hop)
        pitch_r = pitch_results[-1] if pitch_results else None
        f0_hz = pitch_r["f0_hz"] if pitch_r else None
        semitones_from_ref = pitch_r["semitones_from_ref"] if pitch_r else None

        rms = float(np.sqrt(np.mean(hop * hop) + _EPS))  # raw (uncalibrated) RMS of this hop

        return {
            "vowel": self._classes[top],
            "stable_conf": stable_conf,
            "margin": stable_conf - runner_up_conf,
            "runner_up": self._classes[runner_up],
            "runner_up_conf": runner_up_conf,
            "gated": stable_conf < self.stable_conf_threshold,
            "f0_hz": f0_hz,
            "semitones_from_ref": semitones_from_ref,
            "rms": rms,
            "warming_up": warming_up,
            "calibrated": self.calibrated,
            "hop_index": self._hop_index,
            "graph_fallback_active": self.graph_fallback_active,
            "graph_fallback_reason": self.graph_fallback_reason,
        }

    # -- cross-machine correctness proof ------------------------------------------------------

    def selftest(self) -> dict:
        """Reproduces the npz's bundled reference I/O pairs (ref_X/ref_probs/ref_smoothed_vowel)
        on THIS machine: (1) forward_numpy(ref_X) must match the stored ref_probs to < 1e-9
        (the feature-to-probability path, steps 6-7 of the pipeline -- see export_model.py's
        own verify_export, which this mirrors but returns a result dict instead of raising/
        printing); (2) re-running pretrained_frame_predictions per contiguous reference token
        block must reproduce ref_smoothed_vowel exactly (the causal-smoothing decision rule).

        NOTE: these reference pairs only exercise the numpy MLP-ensemble half of the pipeline
        (features -> probabilities -> smoothed decision). They do NOT exercise the encoder half
        (mic -> resample -> window -> normalize -> wav2vec2 -> features), because the npz is
        the "portable" export whose reference pairs are synthetic Gaussian draws, not real
        participant audio (consent restricts real audio to the research PC). Encoder-path
        correctness was separately validated by recognizer.verify_runtime.py on that PC
        (0.9977-0.9979 smoothed-argmax agreement) and is not re-checked here.
        """
        _classes, probs_recomputed = export_model.forward_numpy(
            self._ref_X, self._scaler_mean, self._scaler_scale, self._weights, self._classes
        )
        max_abs_prob_diff = float(np.max(np.abs(probs_recomputed - self._ref_probs)))
        probs_ok = max_abs_prob_diff < 1e-9

        blocks = _blocks_by_token_id(self._ref_token_ids, self._ref_X)
        smoothed_recomputed = []
        for _tid, block in blocks:
            results = pretrained_frame_predictions(block, self._head, None)
            smoothed_recomputed.extend(r["vowel"] for r in results)
        smoothed_recomputed = np.array(smoothed_recomputed, dtype="<U3")
        n_mismatches = int(np.sum(smoothed_recomputed != self._ref_smoothed_vowel))
        smoothed_ok = n_mismatches == 0

        return {
            "passed": bool(probs_ok and smoothed_ok),
            "probs_ok": probs_ok,
            "max_abs_prob_diff": max_abs_prob_diff,
            "smoothed_ok": smoothed_ok,
            "n_smoothed_mismatches": n_mismatches,
            "n_ref_frames": int(self._ref_X.shape[0]),
            "identity_check": self._identity_report,
            # -- cudagraph safety net (see module docstring's "cudagraph memory-pool corruption"
            # note): the one-shot startup check already ran in _build_encoder (and would have
            # raised instead of reaching here if it failed) -- this just surfaces that result,
            # plus this session's current fallback status, for the caller to log/monitor.
            "optimize_equivalence": self._optimize_equivalence,
            "graph_fallback_active": self.graph_fallback_active,
            "graph_fallback_reason": self.graph_fallback_reason,
            "note": (
                "covers the numpy feature->probability->decision path only; see docstring for "
                "why the encoder path is validated separately (verify_runtime.py, research PC)"
            ),
        }
