"""python -m recognizer.bench_latency --model facebook/wav2vec2-base --device cuda --dtype fp32

STANDALONE LATENCY BENCHMARK, NOT AN ACCURACY EXPERIMENT. Uses synthetic random audio only --
no dataset, no VowelModel training. The question this answers: streaming_pretrained.py measured
accuracy for an 800ms-causal-window + frozen-wav2vec2-layer-12 + LDA pipeline, but it computes
windows in BATCHES of 48 for an offline LOSO sweep. Real-time streaming cannot batch: every new
~20ms hop of audio must go through the SAME pipeline as a single window (batch size 1), the
instant it arrives. This script simulates that streaming loop with dummy audio and times each
of the 5 per-hop components separately, to answer: does the batch-size-1 forward pass fit inside
the hop budget?

Reuses, unmodified, from recognizer.pretrained: resample_48k_to_16k (the project's one and only
resampling method). Does not import streaming_pretrained's private helpers across module
boundaries except _receptive_field_samples's formula, which is copied verbatim (trivial, and
copying avoids reaching into a leading-underscore name in another module) -- same for
_normalize_window's per_window z-score formula, which is THE winning normalization measured
there (CHOSEN_NORM) and is copied verbatim here, not re-derived.

Does not modify pretrained.py / streaming_pretrained.py / model.py -- import-only, or copy a
tiny formula, per task constraints.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .pretrained import resample_48k_to_16k

LAYER_CAP = 12  # "layer 12" per task; adapted per-model as min(LAYER_CAP, num_hidden_layers)


# -- copied formulas (see module docstring for why these are copies, not cross-module imports) ----


def _receptive_field_samples(model) -> int:
    """Samples of raw 16kHz audio needed to produce exactly 1 conv-feature-extractor output
    frame. Copied verbatim from streaming_pretrained._receptive_field_samples."""
    rf = 1
    for k, s in zip(reversed(model.config.conv_kernel), reversed(model.config.conv_stride)):
        rf = (rf - 1) * s + k
    return rf


def _normalize_window_per_window(x: np.ndarray) -> np.ndarray:
    """per_window z-score -- the CHOSEN_NORM winner from streaming_pretrained.py. Copied
    verbatim from streaming_pretrained._normalize_window(norm_mode="per_window")."""
    x = x.astype(np.float32)
    m = float(x.mean())
    v = float(x.var())
    return (x - m) / np.sqrt(v + 1e-7)


# -- model loading / truncation ------------------------------------------------------------------


def load_model(model_name: str, device: str):
    from transformers import AutoFeatureExtractor, AutoModel

    fe = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(device)
    return fe, model


def make_truncated(model, n_layers: int):
    """Deep-copies model and keeps only the first n_layers transformer layers. Never mutates
    the original model (needed intact for the identity check's "full" side)."""
    truncated = copy.deepcopy(model)
    truncated.encoder.layers = truncated.encoder.layers[:n_layers]
    return truncated


def run_identity_check(model, truncated, window_len: int, layer_idx: int, device: str, torch_dtype):
    """Feeds ONE fixed random window through both full and truncated models, compares
    hidden_states[layer_idx]. Returns (diff_naive, diff_patched_or_None, patched: bool,
    encoder_class_name, had_layer_norm_attr: bool).

    See module docstring / task context: kresnik/wav2vec2-large-xlsr-korean likely uses the
    "stable layer norm" wav2vec2 variant, whose encoder applies a final self.layer_norm AFTER
    the per-layer loop that populates output_hidden_states. hidden_states[layer_idx] from a
    FULL stack is captured mid-stack (pre-final-norm); from a model truncated to exactly
    layer_idx layers, that same index is now the LAST entry in the loop and gets hit by that
    final norm -- a real architectural mismatch, not a bug, if it appears.
    """
    torch.manual_seed(0)
    x = torch.randn(1, window_len, dtype=torch_dtype, device=device)
    mask = torch.ones(1, window_len, dtype=torch.int64, device=device)

    with torch.no_grad():
        out_full = model(x, attention_mask=mask, output_hidden_states=True)
        hs_full = out_full.hidden_states[layer_idx]
        out_trunc = truncated(x, attention_mask=mask, output_hidden_states=True)
        hs_trunc = out_trunc.hidden_states[layer_idx]

    diff_naive = (hs_full.float() - hs_trunc.float()).abs().max().item()

    encoder_cls = type(model.encoder).__name__
    has_ln = hasattr(truncated.encoder, "layer_norm")
    diff_patched = None
    patched = False
    if diff_naive > 1e-3 and has_ln:
        patched = True
        truncated.encoder.layer_norm = torch.nn.Identity()
        with torch.no_grad():
            out_trunc2 = truncated(x, attention_mask=mask, output_hidden_states=True)
            hs_trunc2 = out_trunc2.hidden_states[layer_idx]
        diff_patched = (hs_full.float() - hs_trunc2.float()).abs().max().item()

    return diff_naive, diff_patched, patched, encoder_cls, has_ln


# -- timing helpers ------------------------------------------------------------------------------


def _sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()


def _stats_ms(seconds_list: list[float]) -> dict:
    arr = np.asarray(seconds_list, dtype=np.float64) * 1000.0
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


COMPONENTS = ["resample", "window_assembly", "normalize", "encoder_forward", "lda_softmax"]


# -- overhead-reduction optimizations (CUDA graphs / torch.compile) ------------------------------


def build_forward_fn(forward_model, layer_idx: int, optimize: str, device: str,
                      torch_dtype, context_samples_16k: int):
    """Returns (forward_fn, extra) where forward_fn(input_values, attention_mask) -> Tensor
    (the layer_idx hidden state at the last token, shape (1, hidden_size), still on device).

    optimize == "none": plain eager forward, no_grad.
    optimize == "compile": eager forward wrapped in torch.compile(mode="reduce-overhead").
        NOTE: compilation happens lazily on the first call(s) to the returned callable --
        callers MUST warm up (discarded, untimed) calls before timing, enough for compilation
        to finish. This function does not itself call forward_fn.
    optimize == "cudagraph": manual torch.cuda.CUDAGraph capture against static input/mask
        buffers of the fixed window shape. Capture happens INSIDE this function (after a
        required side-stream warmup per torch docs) so the returned forward_fn is replay-only;
        each call copies the new window into the static input buffer and calls graph.replay().
    """

    @torch.no_grad()
    def eager_fwd(input_values, attention_mask):
        out = forward_model(input_values, attention_mask=attention_mask, output_hidden_states=True)
        hs = out.hidden_states[layer_idx]
        return hs[:, -1, :]

    if optimize == "none":
        return eager_fwd, None

    if optimize == "compile":
        compiled = torch.compile(eager_fwd, mode="reduce-overhead")
        return compiled, None

    if optimize == "cudagraph":
        if device != "cuda":
            raise ValueError("--optimize cudagraph requires --device cuda")
        static_input = torch.zeros((1, context_samples_16k), dtype=torch_dtype, device=device)
        static_mask = torch.ones((1, context_samples_16k), dtype=torch.int64, device=device)

        def _capture_with(mask_for_capture):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    eager_fwd(static_input, mask_for_capture)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = eager_fwd(static_input, mask_for_capture)
            return g, out

        # First attempt: pass the real (all-ones) attention mask, exactly like the "none" /
        # "compile" paths. This is EXPECTED TO FAIL on this model: transformers'
        # Wav2Vec2Model._get_feature_vector_attention_mask (reached whenever attention_mask is
        # not None) builds a fresh mask tensor and does an index_put_ that triggers a
        # CPU<->CUDA copy, which torch.cuda.CUDAGraph capture forbids. Reported, not hidden.
        used_mask_none_fallback = False
        try:
            graph, static_output = _capture_with(static_mask)
            mask_mode = "static_mask (ones)"
        except RuntimeError as e:
            print(
                f"[bench_latency] cudagraph capture with attention_mask=ones FAILED: {e!r}. "
                f"Root cause: Wav2Vec2Model._get_feature_vector_attention_mask only runs when "
                f"attention_mask is not None, and that path allocates/indexes a tensor in a way "
                f"that forces a CPU<->CUDA sync -- illegal mid-capture. FALLING BACK to "
                f"attention_mask=None for the captured graph. This is only valid because our "
                f"window is ALWAYS the full fixed length with no padding, so an all-ones mask is "
                f"mathematically a no-op -- verified separately (see optimize_equivalence diff "
                f"below, and the mask-ones-vs-None check reported in the run). Not a silent "
                f"workaround: flagged here and in the final report."
            )
            used_mask_none_fallback = True
            graph, static_output = _capture_with(None)
            mask_mode = "None (fallback, verified no-op for unpadded fixed-length window)"

        print(f"[bench_latency] cudagraph captured successfully using attention_mask={mask_mode}")

        def graph_fwd(input_values, attention_mask):
            static_input.copy_(input_values)
            graph.replay()
            return static_output

        return graph_fwd, (static_input, static_mask, graph, used_mask_none_fallback)

    raise ValueError(f"unknown optimize mode: {optimize}")


def verify_optimize_equivalence(forward_model, layer_idx: int, forward_fn, optimize: str,
                                 device: str, torch_dtype, context_samples_16k: int):
    """Feeds ONE fixed random window through the plain eager baseline and through forward_fn,
    returns max abs diff (float32). Returns None for optimize == 'none' (nothing to compare)."""
    if optimize == "none":
        return None
    torch.manual_seed(123)
    x = (torch.randn(1, context_samples_16k, dtype=torch.float32, device=device) * 0.05).to(torch_dtype)
    mask = torch.ones(1, context_samples_16k, dtype=torch.int64, device=device)
    with torch.no_grad():
        out = forward_model(x, attention_mask=mask, output_hidden_states=True)
        baseline = out.hidden_states[layer_idx][:, -1, :].float()
    opt_out = forward_fn(x, mask).detach().float()
    diff = (baseline - opt_out).abs().max().item()
    return diff


def run_bench(args) -> dict:
    device = args.device
    torch_dtype = torch.float16 if args.dtype == "fp16" else torch.float32

    if device == "cpu" and args.dtype == "fp16":
        print(
            "[bench_latency] WARNING: --device cpu --dtype fp16 requested. CPU fp16 matmul is "
            "often unsupported or much slower than fp32 on this hardware. Proceeding as "
            "requested -- not silently overriding to fp32. If the forward pass raises, that "
            "error will surface as-is."
        )

    print(f"[bench_latency] loading {args.model} on {device}...")
    fe, model = load_model(args.model, device)
    model.eval()
    if args.dtype == "fp16":
        model = model.half()
    num_hidden_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    layer_idx = min(LAYER_CAP, num_hidden_layers)
    print(
        f"[bench_latency] {args.model}: num_hidden_layers={num_hidden_layers} hidden_size={hidden_size} "
        f"-> reading hidden_states[{layer_idx}]"
    )
    if num_hidden_layers <= LAYER_CAP:
        print(
            f"[bench_latency] note: model has only {num_hidden_layers} layers (<= {LAYER_CAP}); "
            f"--layers-truncated is a no-op for this model (truncated == full)."
        )

    context_samples_16k = round(args.context_ms / 1000.0 * 16000)
    rf = _receptive_field_samples(model)
    if context_samples_16k < rf:
        print(
            f"[bench_latency] WARNING: context window ({context_samples_16k} samples @16kHz) is "
            f"SMALLER than this model's receptive field ({rf} samples) -- forward pass may "
            f"produce 0 or degenerate output frames."
        )
    else:
        print(f"[bench_latency] context window = {context_samples_16k} samples @16kHz, receptive field = {rf} samples (OK)")

    forward_model = model
    identity_report = None
    if args.layers_truncated:
        truncated = make_truncated(model, layer_idx)
        truncated.eval()
        diff_naive, diff_patched, patched, encoder_cls, has_ln = run_identity_check(
            model, truncated, context_samples_16k, layer_idx, device, torch_dtype
        )
        identity_report = {
            "encoder_class": encoder_cls,
            "has_layer_norm_attr": has_ln,
            "diff_naive_truncation": diff_naive,
            "patched_applied": patched,
            "diff_patched_truncation": diff_patched,
        }
        print(f"[bench_latency] identity check: encoder_class={encoder_cls} diff_naive={diff_naive:.6g}")
        if patched:
            print(
                f"[bench_latency] naive truncation diff ({diff_naive:.6g}) > 1e-3 -- this is the "
                f"stable-layer-norm mismatch the task warned about (encoder's final self.layer_norm "
                f"now lands on the truncated stack's last layer). Patched truncated.encoder.layer_norm "
                f"= Identity(); diff_patched={diff_patched:.6g}."
            )
            forward_model = truncated
            forward_model.encoder.layer_norm = torch.nn.Identity()
        else:
            print(
                f"[bench_latency] no stable-layer-norm mismatch observed (diff={diff_naive:.6g} <= 1e-3, "
                f"or encoder has no separate layer_norm attribute) -- benchmarking plain truncated model."
            )
            forward_model = truncated
    print(
        f"[bench_latency] benchmarking with layers_truncated={args.layers_truncated} "
        f"(forward model has {len(forward_model.encoder.layers)} transformer layers)"
    )

    # -- build the forward callable for the requested overhead-reduction optimization ------------
    print(f"[bench_latency] optimize={args.optimize}: building forward_fn...")
    forward_fn, _opt_extra = build_forward_fn(
        forward_model, layer_idx, args.optimize, device, torch_dtype, context_samples_16k
    )
    optimize_equiv_diff = verify_optimize_equivalence(
        forward_model, layer_idx, forward_fn, args.optimize, device, torch_dtype, context_samples_16k
    )
    if optimize_equiv_diff is not None:
        print(
            f"[bench_latency] optimize={args.optimize} equivalence check vs unoptimized eager "
            f"path: max_abs_diff={optimize_equiv_diff:.6g}"
        )

    # -- synthetic LDA head (random coef/intercept of the correct shape; see task context) --------
    rng = np.random.default_rng(0)
    n_classes = 8  # v7 vowels + "sil"
    lda_coef = (rng.standard_normal((n_classes, hidden_size)) * 0.01).astype(np.float64)
    lda_intercept = (rng.standard_normal(n_classes) * 0.01).astype(np.float64)

    def lda_softmax(vec: np.ndarray) -> np.ndarray:
        scores = vec[None, :].astype(np.float64) @ lda_coef.T + lda_intercept
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return exp / exp.sum(axis=1, keepdims=True)

    # -- ring buffers (synthetic dummy audio; values don't matter, only shapes/dtypes) -------------
    hop_samples_48k = round(args.hop_ms / 1000.0 * 48000)
    context_samples_48k = round(args.context_ms / 1000.0 * 48000)

    ring48 = (np.random.randn(context_samples_48k).astype(np.float32) * 0.05)
    ring16 = (np.random.randn(context_samples_16k).astype(np.float32) * 0.05)

    def one_hop(timed: bool):
        """Runs one simulated hop. If timed, returns dict of component seconds + direct total
        seconds; if not (warmup), returns None."""
        nonlocal ring48, ring16

        new48 = (np.random.randn(hop_samples_48k).astype(np.float32) * 0.05)

        t_total0 = time.perf_counter()

        # 1. resample -- only the NEW hop chunk, not the whole buffer.
        t0 = time.perf_counter()
        new16 = resample_48k_to_16k(new48).astype(np.float32)
        t_resample = time.perf_counter() - t0

        # 2. window assembly -- shift ring buffers in place.
        t0 = time.perf_counter()
        n48 = new48.shape[0]
        if n48 >= ring48.shape[0]:
            ring48[:] = new48[-ring48.shape[0]:]
        else:
            ring48[:-n48] = ring48[n48:]
            ring48[-n48:] = new48
        n16 = new16.shape[0]
        if n16 >= ring16.shape[0]:
            ring16[:] = new16[-ring16.shape[0]:]
        else:
            ring16[:-n16] = ring16[n16:]
            ring16[-n16:] = new16
        window = ring16.copy()
        t_window = time.perf_counter() - t0

        # 3. normalization -- per_window z-score over the FULL assembled window.
        t0 = time.perf_counter()
        normed = _normalize_window_per_window(window)
        t_norm = time.perf_counter() - t0

        # 4. encoder forward -- batch size 1, timed with CUDA sync on both ends.
        _sync(device)
        t0 = time.perf_counter()
        input_values = torch.from_numpy(normed).to(dtype=torch_dtype, device=device).unsqueeze(0)
        attention_mask = torch.ones((1, normed.shape[0]), dtype=torch.int64, device=device)
        vec_t = forward_fn(input_values, attention_mask)
        vec = vec_t[0].detach().to(torch.float32).cpu().numpy()
        _sync(device)
        t_encoder = time.perf_counter() - t0

        # 5. LDA + softmax -- numpy, CPU.
        t0 = time.perf_counter()
        _ = lda_softmax(vec)
        t_lda = time.perf_counter() - t0

        t_total = time.perf_counter() - t_total0

        if not timed:
            return None
        return {
            "resample": t_resample,
            "window_assembly": t_window,
            "normalize": t_norm,
            "encoder_forward": t_encoder,
            "lda_softmax": t_lda,
            "_total_direct": t_total,
        }

    print(f"[bench_latency] warmup: {args.warmup} iterations (discarded)...")
    warmup_iter_ms = []
    for _ in range(args.warmup):
        _sync(device)
        _tw0 = time.perf_counter()
        one_hop(timed=False)
        _sync(device)
        warmup_iter_ms.append((time.perf_counter() - _tw0) * 1000.0)
    if args.optimize == "compile" and warmup_iter_ms:
        tail = warmup_iter_ms[-5:] if len(warmup_iter_ms) >= 5 else warmup_iter_ms
        steady = float(np.median(tail))
        stabilized_at = None
        for idx, v in enumerate(warmup_iter_ms):
            if v <= steady * 1.5:
                stabilized_at = idx + 1  # 1-indexed count of warmup iters needed
                break
        print(
            f"[bench_latency] compile warmup diagnostics: per-iter ms (first 10) = "
            f"{[round(v, 1) for v in warmup_iter_ms[:10]]} ... (last 5) = {[round(v, 1) for v in tail]}; "
            f"stabilized after ~{stabilized_at} warmup iteration(s) (total warmup given = {args.warmup})"
        )

    print(f"[bench_latency] timed run: {args.iters} iterations...")
    per_component = {c: [] for c in COMPONENTS}
    total_direct = []
    for _ in range(args.iters):
        rec = one_hop(timed=True)
        for c in COMPONENTS:
            per_component[c].append(rec[c])
        total_direct.append(rec["_total_direct"])

    stats = {c: _stats_ms(per_component[c]) for c in COMPONENTS}
    stats_total_direct = _stats_ms(total_direct)
    summed_per_iter = [sum(rec_vals) for rec_vals in zip(*(per_component[c] for c in COMPONENTS))]
    stats_total_summed = _stats_ms(summed_per_iter)

    budget_ms = float(args.hop_ms)
    p95_direct = stats_total_direct["p95"]
    fits = p95_direct < budget_ms
    headroom = budget_ms / p95_direct if p95_direct > 0 else float("inf")

    report = {
        "generated_at": datetime.now().isoformat(),
        "args": {
            "model": args.model,
            "device": device,
            "dtype": args.dtype,
            "layers_truncated": args.layers_truncated,
            "optimize": args.optimize,
            "hop_ms": args.hop_ms,
            "context_ms": args.context_ms,
            "warmup": args.warmup,
            "iters": args.iters,
        },
        "model_info": {
            "num_hidden_layers": num_hidden_layers,
            "hidden_size": hidden_size,
            "layer_idx_read": layer_idx,
            "receptive_field_samples_16k": rf,
            "context_samples_16k": context_samples_16k,
        },
        "identity_check": identity_report,
        "optimize_equivalence_max_abs_diff": optimize_equiv_diff,
        "warmup_iter_ms": warmup_iter_ms,
        "component_stats_ms": stats,
        "total_summed_ms": stats_total_summed,
        "total_direct_ms": stats_total_direct,
        "budget_ms": budget_ms,
        "fits_realtime": fits,
        "headroom_factor": headroom,
    }

    _print_verdict(report)
    return report


def _print_verdict(report: dict) -> None:
    a = report["args"]
    stats = report["component_stats_ms"]
    ts = report["total_summed_ms"]
    td = report["total_direct_ms"]
    budget = report["budget_ms"]
    p95 = td["p95"]
    headroom = report["headroom_factor"]
    fits = report["fits_realtime"]

    names = {
        "resample": "1. resample",
        "window_assembly": "2. window_assembly",
        "normalize": "3. normalize",
        "encoder_forward": "4. encoder_forward",
        "lda_softmax": "5. lda_softmax",
    }

    print()
    print("=== VERDICT ===")
    print(
        f"model={a['model']} device={a['device']} dtype={a['dtype']} "
        f"layers_truncated={a['layers_truncated']} optimize={a['optimize']} hop_ms={a['hop_ms']}"
    )
    print(f"{'component breakdown (ms):':<36}{'p50':>8}{'p95':>9}{'p99':>9}{'mean':>9}")
    for key, label in names.items():
        s = stats[key]
        print(f"  {label:<34}{s['p50']:>8.3f}{s['p95']:>9.3f}{s['p99']:>9.3f}{s['mean']:>9.3f}")
    print(f"  {'TOTAL (sum of components)':<34}{ts['p50']:>8.3f}{ts['p95']:>9.3f}{ts['p99']:>9.3f}{ts['mean']:>9.3f}")
    print(f"  {'TOTAL (direct timer)':<34}{td['p50']:>8.3f}{td['p95']:>9.3f}{td['p99']:>9.3f}{td['mean']:>9.3f}")
    print(f"real-time budget (hop_ms)          = {budget:.2f} ms")
    verdict_word = "FITS" if fits else "DOES NOT FIT"
    margin_note = ""
    if fits and headroom < 1.5:
        margin_note = "  (fits, but headroom < 1.5x -- thin margin)"
    elif fits:
        margin_note = "  (comfortably fits)"
    print(
        f"p95 total (direct) / budget        = {p95 / budget:.2f}  -> {verdict_word} "
        f"(headroom factor = budget/p95 = {headroom:.2f}x){margin_note}"
    )
    print("=== /VERDICT ===")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--layers-truncated", action="store_true")
    ap.add_argument("--optimize", choices=["none", "compile", "cudagraph"], default="none",
                     help="overhead-reduction strategy for the encoder forward pass")
    ap.add_argument("--hop-ms", type=float, default=20.0)
    ap.add_argument("--model", default="kresnik/wav2vec2-large-xlsr-korean")
    ap.add_argument("--context-ms", type=float, default=800.0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.device == "cpu" and not args.layers_truncated:
        pass  # no special handling needed; left explicit for readability

    if args.optimize == "compile" and args.warmup < 40:
        print(
            f"[bench_latency] --optimize compile: bumping --warmup from {args.warmup} to 40 -- "
            f"torch.compile(mode='reduce-overhead') compiles lazily on the first call(s); "
            f"timed iterations must not include compilation. See compile warmup diagnostics "
            f"printed below for how many iterations were actually needed."
        )
        args.warmup = 40

    report = run_bench(args)

    out_dir = Path("reports")
    if args.out:
        out_path = Path(args.out)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_slug = args.model.replace("/", "__")
        out_path = out_dir / f"bench_latency_{model_slug}_{args.dtype}_{ts}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[bench_latency] saved {out_path}")


if __name__ == "__main__":
    main()
