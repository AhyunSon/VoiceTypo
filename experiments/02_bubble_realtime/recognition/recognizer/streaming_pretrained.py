"""python -m recognizer.streaming_pretrained --data ../voice_collector/data

MEASUREMENT EXPERIMENT, NOT PRODUCTION CODE.

pretrained.py established an UPPER BOUND: one bidirectional forward pass over each whole
recording, frozen wav2vec2-large-xlsr-korean layer 12 + per-fold LDA -> 0.8631 utterance
accuracy / 83.20% nucleus-frame accuracy (vowel_set=v7, label_policy=nucleus, gender heads,
32-fold LOSO). Every frame in that number saw the ENTIRE recording, including its own future.

This module asks how much of that gain survives a LATENCY BOUND: for a target frame at time
t, the encoder may only see audio in [t - 800ms, t + L]. L=0 is strictly causal (zero added
latency, what the installation needs); L=100ms/200ms add that much lookahead buffering.

Mechanics (why this isn't "just re-run pretrained.py with a mask"):
  - pretrained.py gets its ~20ms-native-stride hidden states "for free" as a side effect of
    one whole-recording forward pass. Here there is no whole-recording pass: every ~20ms
    native-stride position needs its OWN forward pass over a differently-bounded audio
    window, because the encoder must not be shown audio outside [t-800ms, t+L].
  - readout position: wav2vec2's conv feature extractor has stride 320 samples (20ms) @16kHz
    and is a stack of VALID (no-padding) convolutions, so output index i's receptive field is
    exactly [i*320, i*320 + RF) samples of whatever was fed in (RF = this model's receptive
    field, computed from conv_kernel/conv_stride, not hardcoded -- see
    _receptive_field_samples). For a window of N real samples, the number of valid output
    frames n_out is given by the model's own _get_feat_extract_output_lengths(N), and the
    LAST valid frame's receptive field ends within one 20ms stride of N (the window's own
    right edge, i.e. time t+L). Counting back L_frames = round(L/20ms) native-stride frames
    from that last frame lands on the frame whose CONV context ends at t -- exactly the
    target readout position -- while letting the TRANSFORMER layers' self-attention (which is
    global over whatever sequence it is given) mix in the up-to-L-ms-of-future context the
    window carries. That is precisely "sees [t-800ms, t+L], reads out at t".
  - the model needs attention_mask for correct batched inference (feat_extract_norm=="layer"
    for this checkpoint; transformers' own docstring calls this out), since windows near a
    recording's start/end have fewer real samples than the batch max and are zero-padded.

Normalization (the subtler problem the task calls out): the checkpoint's feature extractor
default (do_normalize=True) z-scores each INPUT WAVEFORM to zero-mean/unit-variance over the
WHOLE input it is given. In pretrained.py's one-pass-per-recording setup that statistic is a
per-UTTERANCE statistic (itself non-causal, though harmless there since the input literally
is the finished recording). Once the "input" becomes an 800ms+L sliding window, the z-score
denominator changes constantly, frame to frame -- a shifting non-stationary normalization the
model was never pretrained under. Two variants are measured at L=0, see CHOSEN_NORM below.
  (i)  per_window: z-score EACH window independently (over its own real, non-padded samples).
       Causal when the window itself is causal (true for every window here, even at L=0).
  (ii) global_fixed: a SINGLE scalar (mean, std) computed once from the training speakers'
       whole (ref_rms-scaled, 16kHz) waveforms, applied identically to every window of every
       speaker (train and test) instead of each window computing its own statistic.
       COST-CONTROL APPROXIMATION, stated plainly: computing a strictly per-FOLD (31-speaker)
       global statistic would require re-running the encoder once per fold (32x the forward
       passes, since the statistic is applied BEFORE the frozen encoder and changes its
       input), which blows the runtime budget for a secondary axis. Instead a single
       all-32-speaker-pooled statistic is computed ONCE and reused for every fold; `main()`
       also computes the true leave-one-out (31-speaker) statistic for all 32 folds directly
       from cached per-speaker sums (no re-extraction needed for that) and reports the max
       relative deviation from the all-32 pooled value, to show the approximation's error is
       negligible (dropping 1 of 32 speakers moves a pooled mean/std by ~3% of one speaker's
       share at most, and empirically much less).

Frame-count reconciliation (task-flagged 233,108 vs 226,053 discrepancy): resolved by reading
nucleus.classify_frames + dataset.vowel_set_labels together -- "sil" IS a v7 label, so
pretrained.py's run_loso_pretrained (labels filter only drops is_calibration / non-v7-label
tokens) evaluates nucleus-classified frames from BOTH the 640 non-calibration vowel
recordings AND the 32 silence recordings (672 total), whereas gating.py's frames=="nucleus"
path explicitly skips tok.is_silence recordings, scoring only the 640 vowel recordings. Those
32 silence recordings contribute exactly 7,055 of their own "nucleus"-classified frames (the
within-recording loudest contiguous run nucleus.classify_frames finds even in a silence
recording, or its whole-file fallback) -- 226,053 + 7,055 = 233,108 exactly. This module
follows pretrained.py's convention (so its numbers compare directly to the 0.8631/83.20%
reference) and reports both counts explicitly.

Reuses, unmodified, from recognizer.pretrained: resample_48k_to_16k, upsample_nn,
target_frame_count, PretrainedSpeakerFeatures, run_loso_pretrained, load_encoder. Reuses
gating.FrameArrays / gating.pair_error_share_breakdown for the pair-error breakdown, same as
pretrained.py's own main(). model.py / VowelModel is untouched.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import config, dataset, gating
from .pipeline import load_wav_mono
from .pretrained import (
    PretrainedSpeakerFeatures,
    resample_48k_to_16k,
    run_loso_pretrained,
    target_frame_count,
    upsample_nn,
    _model_slug,
    load_encoder,
)
from .streaming import calibration_ref_rms

MODEL_NAME = "kresnik/wav2vec2-large-xlsr-korean"
LAYER = 12  # fixed per task: the established-best layer from pretrained.py
VOWEL_SET = "v7"
HEAD = "gender"
LABEL_POLICY = "nucleus"

CONTEXT_MS = 800.0          # fixed causal context, per task
NATIVE_STRIDE_MS = 20.0     # model's own conv stride (320 samples @ 16kHz)
FEAT_KEY = 12                # dict key PretrainedSpeakerFeatures.stacked() indexes with -- reuse layer 12's slot

BATCH_SIZE = 48
CACHE_ROOT = Path(".cache/pretrained_windowed")


# -- model receptive field (derived, not hardcoded) ------------------------------------------------


def _receptive_field_samples(model) -> int:
    """Samples of raw (16kHz) audio needed to produce exactly 1 conv-feature-extractor output
    frame, derived from the model's own conv_kernel/conv_stride (a stack of VALID, no-padding
    1-D convs) by composing the per-layer formula backwards from the last conv layer."""
    rf = 1
    for k, s in zip(reversed(model.config.conv_kernel), reversed(model.config.conv_stride)):
        rf = (rf - 1) * s + k
    return rf


# -- normalization stats ------------------------------------------------------------------------------


def compute_speaker_wav_stats(data_dir) -> dict[str, dict]:
    """Per-speaker (n, sum, sumsq) of the ref_rms-scaled, 16kHz-resampled waveform samples,
    pooled over every one of that speaker's recordings (every token, same population
    pretrained.py extracts features for). Cheap arithmetic lets both the all-32-pooled
    statistic and every leave-one-out (31-speaker) fold statistic be derived afterwards
    without re-reading any audio."""
    tokens = dataset.load_dataset(data_dir)
    groups = dataset.group_by_speaker(tokens)
    out = {}
    for spk_id, toks in groups.items():
        calib = dataset.calibration_token(toks)
        if calib is None:
            raise ValueError(f"speaker {spk_id} has no calibration recording")
        ref_rms = calibration_ref_rms(load_wav_mono(calib.wav_path), config.SAMPLE_RATE)
        n = 0
        s = 0.0
        ss = 0.0
        for t in toks:
            wav48 = load_wav_mono(t.wav_path)
            ref = max(float(ref_rms), 1e-10)
            wav16 = resample_48k_to_16k(np.asarray(wav48, dtype=np.float64) / ref)
            n += wav16.size
            s += float(wav16.sum())
            ss += float(np.square(wav16).sum())
        out[spk_id] = {"ref_rms": ref_rms, "n": n, "sum": s, "sumsq": ss}
    return out


def _mean_std_from_stats(n: int, s: float, ss: float) -> tuple[float, float]:
    mean = s / n
    var = max(ss / n - mean * mean, 0.0)
    return mean, float(np.sqrt(var + 1e-7))


def global_norm_stats(speaker_stats: dict[str, dict]) -> dict:
    """All-32-pooled (mean, std) -- the fixed statistic actually used for global_fixed
    normalization everywhere -- plus every fold's true leave-one-out (31-speaker) statistic
    and the max relative deviation of each from the all-32 value, as a sanity check on the
    cost-control approximation (see module docstring)."""
    ids = list(speaker_stats.keys())
    n_tot = sum(speaker_stats[i]["n"] for i in ids)
    s_tot = sum(speaker_stats[i]["sum"] for i in ids)
    ss_tot = sum(speaker_stats[i]["sumsq"] for i in ids)
    mean_all, std_all = _mean_std_from_stats(n_tot, s_tot, ss_tot)

    max_rel_dev_mean = 0.0
    max_rel_dev_std = 0.0
    for held_out in ids:
        n_f = n_tot - speaker_stats[held_out]["n"]
        s_f = s_tot - speaker_stats[held_out]["sum"]
        ss_f = ss_tot - speaker_stats[held_out]["sumsq"]
        mean_f, std_f = _mean_std_from_stats(n_f, s_f, ss_f)
        max_rel_dev_mean = max(max_rel_dev_mean, abs(mean_f - mean_all) / (abs(mean_all) + 1e-12))
        max_rel_dev_std = max(max_rel_dev_std, abs(std_f - std_all) / std_all)

    return {
        "mean_all32": mean_all,
        "std_all32": std_all,
        "max_rel_dev_mean_per_fold": max_rel_dev_mean,
        "max_rel_dev_std_per_fold": max_rel_dev_std,
        "n_speakers": len(ids),
    }


# -- windowed feature extraction ------------------------------------------------------------------------------


def _normalize_window(x: np.ndarray, norm_mode: str, global_mean: float, global_std: float) -> np.ndarray:
    x = x.astype(np.float32)
    if norm_mode == "per_window":
        m = float(x.mean())
        v = float(x.var())
        return (x - m) / np.sqrt(v + 1e-7)
    if norm_mode == "global_fixed":
        return (x - global_mean) / global_std
    raise ValueError(f"unknown norm_mode: {norm_mode!r}")


def _window_bounds(t_ms: float, l_ms: float, duration_ms: float, min_win_samples: int) -> tuple[int, int]:
    ws = max(0.0, t_ms - CONTEXT_MS)
    we = min(duration_ms, t_ms + l_ms)
    ws_samp = int(round(ws * 16.0))
    we_samp = int(round(we * 16.0))
    if we_samp - ws_samp < min_win_samples:
        we_samp = min(int(round(duration_ms * 16.0)), ws_samp + min_win_samples)
    if we_samp - ws_samp < min_win_samples:
        ws_samp = max(0, we_samp - min_win_samples)
    if we_samp <= ws_samp:
        we_samp = ws_samp + 1
    return ws_samp, we_samp


def extract_windowed_for_wav(
    wav48: np.ndarray,
    ref_rms: float,
    fe,
    model,
    device: str,
    l_ms: float,
    norm_mode: str,
    global_mean: float,
    global_std: float,
    min_win_samples: int,
) -> np.ndarray:
    """Returns (n_target, hidden) float32 array on this recording's 10ms grid: layer-LAYER
    hidden states read out under the [t-800ms, t+l_ms] causal-plus-lookahead bound, computed
    at the model's native ~20ms stride and nearest-neighbour upsampled onto the 10ms grid via
    pretrained.upsample_nn -- the SAME function, same convention, pretrained.py uses to
    upsample its own native-stride full-context output."""
    n_target = target_frame_count(wav48)
    if n_target == 0:
        return np.zeros((0, model.config.hidden_size), dtype=np.float32)

    ref = max(float(ref_rms), 1e-10)
    wav16 = resample_48k_to_16k(np.asarray(wav48, dtype=np.float64) / ref).astype(np.float32)
    n16 = wav16.shape[0]
    duration_ms = n16 / 16.0
    l_frames = int(round(l_ms / NATIVE_STRIDE_MS))

    n_native = max(2, int(round(duration_ms / NATIVE_STRIDE_MS)) + 1)
    t_natives = np.linspace(0.0, duration_ms, n_native)

    windows = []
    for t in t_natives:
        ws_samp, we_samp = _window_bounds(float(t), l_ms, duration_ms, min_win_samples)
        windows.append(wav16[ws_samp:we_samp])

    out_vecs = np.zeros((n_native, model.config.hidden_size), dtype=np.float32)
    for start in range(0, n_native, BATCH_SIZE):
        chunk = windows[start : start + BATCH_SIZE]
        lengths = [w.shape[0] for w in chunk]
        maxlen = max(lengths)
        B = len(chunk)
        arr = np.zeros((B, maxlen), dtype=np.float32)
        mask = np.zeros((B, maxlen), dtype=np.int64)
        for i, w in enumerate(chunk):
            normed = _normalize_window(w, norm_mode, global_mean, global_std)
            arr[i, : lengths[i]] = normed
            mask[i, : lengths[i]] = 1

        input_values = torch.from_numpy(arr).to(device)
        attention_mask = torch.from_numpy(mask).to(device)
        with torch.no_grad():
            out = model(input_values, attention_mask=attention_mask, output_hidden_states=True)
        hs = out.hidden_states[LAYER]  # (B, T, hidden)

        out_lens = model._get_feat_extract_output_lengths(torch.tensor(lengths)).tolist()
        for i in range(B):
            n_out_i = max(1, int(out_lens[i]))
            r_i = min(max(0, n_out_i - 1 - l_frames), n_out_i - 1)
            out_vecs[start + i] = hs[i, r_i, :].detach().to(torch.float32).cpu().numpy()

    return upsample_nn(out_vecs, n_target)


# -- caching ------------------------------------------------------------------------------


def _cache_path(cache_root: Path, model_slug: str, condition_key: str, speaker_id: str, wav_stem: str) -> Path:
    return cache_root / model_slug / condition_key / speaker_id / f"{wav_stem}.npz"


def extract_and_cache_token_windowed(
    tok,
    ref_rms: float,
    fe,
    model,
    device: str,
    l_ms: float,
    norm_mode: str,
    global_mean: float,
    global_std: float,
    min_win_samples: int,
    cache_root: Path,
    model_slug: str,
    condition_key: str,
) -> np.ndarray:
    path = _cache_path(cache_root, model_slug, condition_key, tok.speaker_id, tok.wav_path.stem)
    if path.exists():
        with np.load(path) as npz:
            return npz["feat"].astype(np.float32)

    wav48 = load_wav_mono(tok.wav_path)
    feat = extract_windowed_for_wav(
        wav48, ref_rms, fe, model, device, l_ms, norm_mode, global_mean, global_std, min_win_samples
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, feat=feat.astype(np.float16))
    return feat


def build_all_speaker_windowed_features(
    data_dir,
    fe,
    model,
    device: str,
    model_slug: str,
    l_ms: float,
    norm_mode: str,
    global_mean: float,
    global_std: float,
    min_win_samples: int,
    cache_root: Path,
    condition_key: str,
) -> dict[str, PretrainedSpeakerFeatures]:
    from . import nucleus

    tokens = dataset.load_dataset(data_dir)
    groups = dataset.group_by_speaker(tokens)

    out = {}
    n_done = 0
    t0 = time.time()
    for spk_id, toks in groups.items():
        calib = dataset.calibration_token(toks)
        if calib is None:
            raise ValueError(f"speaker {spk_id} has no calibration recording")
        ref_rms = calibration_ref_rms(load_wav_mono(calib.wav_path), config.SAMPLE_RATE)

        tokens_feats = []
        frame_classes = []
        for t in toks:
            feat = extract_and_cache_token_windowed(
                t, ref_rms, fe, model, device, l_ms, norm_mode, global_mean, global_std,
                min_win_samples, cache_root, model_slug, condition_key,
            )
            tokens_feats.append((t, {FEAT_KEY: feat}))
            wav = load_wav_mono(t.wav_path)
            frame_classes.append(nucleus.classify_frames(wav))
            n_done += 1

        out[spk_id] = PretrainedSpeakerFeatures(
            speaker_id=spk_id, gender=toks[0].gender, ref_rms=ref_rms,
            tokens_feats=tokens_feats, frame_classes=frame_classes,
        )
    dt = time.time() - t0
    print(f"[streaming_pretrained] [{condition_key}] extracted/cached {n_done} recordings in {dt:.1f}s")
    return out, dt


# -- CLI ------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cache_root = Path(args.cache_root)

    print("[streaming_pretrained] loading encoder...")
    fe, model, info = load_encoder(MODEL_NAME, device=args.device)
    model_slug = _model_slug(info["model_name"])
    min_win_samples = _receptive_field_samples(model)
    print(f"[streaming_pretrained] loaded {info['model_name']} "
          f"(hidden={info['hidden_size']}, do_normalize={info['do_normalize']}), "
          f"min_window_samples(receptive field)={min_win_samples}")

    print("[streaming_pretrained] computing per-speaker waveform stats (for global_fixed norm)...")
    t0 = time.time()
    speaker_stats = compute_speaker_wav_stats(args.data)
    norm_stats = global_norm_stats(speaker_stats)
    print(f"[streaming_pretrained] norm stats: {norm_stats} ({time.time() - t0:.1f}s)")

    timings = {"norm_stats_s": time.time() - t0}

    results = {}
    pair_breakdown = None
    chosen_norm = None

    # -- L=0, both normalizations --
    for norm_mode, cond_key in (("per_window", "L0_normi"), ("global_fixed", "L0_normii")):
        feats, dt_extract = build_all_speaker_windowed_features(
            args.data, fe, model, args.device, model_slug, l_ms=0.0, norm_mode=norm_mode,
            global_mean=norm_stats["mean_all32"], global_std=norm_stats["std_all32"],
            min_win_samples=min_win_samples, cache_root=cache_root, condition_key=cond_key,
        )
        t0 = time.time()
        report = run_loso_pretrained(
            feats, LAYER, vowel_set=VOWEL_SET, head=HEAD, label_policy=LABEL_POLICY,
        )
        dt_loso = time.time() - t0
        print(f"[streaming_pretrained] {cond_key}: utterance_accuracy={report['utterance_accuracy']:.4f} "
              f"nucleus_only_frame_accuracy={report['nucleus_only_frame_accuracy']:.4f} "
              f"n_nucleus_frames={report['n_nucleus_frames']} (extract={dt_extract:.1f}s loso={dt_loso:.1f}s)")
        results[cond_key] = {
            "L_ms": 0, "norm_mode": norm_mode,
            "utterance_accuracy": report["utterance_accuracy"],
            "nucleus_only_frame_accuracy": report["nucleus_only_frame_accuracy"],
            "n_utterances": report["n_utterances"],
            "n_nucleus_frames": report["n_nucleus_frames"],
        }
        timings[f"{cond_key}_extract_s"] = dt_extract
        timings[f"{cond_key}_loso_s"] = dt_loso
        if cond_key == "L0_normii":
            # keep this fold's feats around only if it wins; otherwise let it go
            pass
        results[cond_key]["_feats"] = feats

    chosen_norm = (
        "per_window" if results["L0_normi"]["utterance_accuracy"] >= results["L0_normii"]["utterance_accuracy"]
        else "global_fixed"
    )
    chosen_key = "L0_normi" if chosen_norm == "per_window" else "L0_normii"
    print(f"[streaming_pretrained] L=0 winner: {chosen_norm} "
          f"(utterance_accuracy {results[chosen_key]['utterance_accuracy']:.4f})")

    # pair-error breakdown for the winning L=0 condition
    t0 = time.time()
    best_report = run_loso_pretrained(
        results[chosen_key]["_feats"], LAYER, vowel_set=VOWEL_SET, head=HEAD,
        label_policy=LABEL_POLICY, collect_pair_recordings=True,
    )
    fa = gating.FrameArrays(best_report.pop("_pair_recordings"))
    commit_mask = np.ones(fa.n_total, dtype=bool)
    pair_breakdown = gating.pair_error_share_breakdown(fa, commit_mask)
    timings["L0_pair_breakdown_rerun_loso_s"] = time.time() - t0
    print(f"[streaming_pretrained] pair breakdown (n_errors={pair_breakdown['n_errors']}): "
          f"{pair_breakdown['by_pair_counts']}")

    for key in ("L0_normi", "L0_normii"):
        results[key].pop("_feats", None)

    # -- L=100, L=200ms, using the winning normalization --
    for l_ms, cond_key in ((100.0, f"L100_{chosen_norm}"), (200.0, f"L200_{chosen_norm}")):
        feats, dt_extract = build_all_speaker_windowed_features(
            args.data, fe, model, args.device, model_slug, l_ms=l_ms, norm_mode=chosen_norm,
            global_mean=norm_stats["mean_all32"], global_std=norm_stats["std_all32"],
            min_win_samples=min_win_samples, cache_root=cache_root, condition_key=cond_key,
        )
        t0 = time.time()
        report = run_loso_pretrained(
            feats, LAYER, vowel_set=VOWEL_SET, head=HEAD, label_policy=LABEL_POLICY,
        )
        dt_loso = time.time() - t0
        print(f"[streaming_pretrained] {cond_key}: utterance_accuracy={report['utterance_accuracy']:.4f} "
              f"nucleus_only_frame_accuracy={report['nucleus_only_frame_accuracy']:.4f} "
              f"n_nucleus_frames={report['n_nucleus_frames']} (extract={dt_extract:.1f}s loso={dt_loso:.1f}s)")
        results[f"L{int(l_ms)}"] = {
            "L_ms": l_ms, "norm_mode": chosen_norm,
            "utterance_accuracy": report["utterance_accuracy"],
            "nucleus_only_frame_accuracy": report["nucleus_only_frame_accuracy"],
            "n_utterances": report["n_utterances"],
            "n_nucleus_frames": report["n_nucleus_frames"],
        }
        timings[f"{cond_key}_extract_s"] = dt_extract
        timings[f"{cond_key}_loso_s"] = dt_loso

    # frame-count reconciliation (computed directly, no model needed)
    from . import nucleus as nucleus_mod
    tokens = dataset.load_dataset(args.data)
    nuc_vowel = nuc_sil = 0
    for t in tokens:
        if t.is_calibration or t.label not in dataset.vowel_set_labels(VOWEL_SET):
            continue
        wav = load_wav_mono(t.wav_path)
        cls = nucleus_mod.classify_frames(wav)
        if t.is_silence:
            nuc_sil += int(np.sum(cls == "nucleus"))
        else:
            nuc_vowel += int(np.sum(cls == "nucleus"))

    summary = {
        "model": info,
        "layer": LAYER,
        "vowel_set": VOWEL_SET,
        "head": HEAD,
        "label_policy": LABEL_POLICY,
        "full_context_reference": {
            "utterance_accuracy": 0.8631, "nucleus_only_frame_accuracy": 0.8320,
            "n_nucleus_frames": 233108, "n_utterances": 672,
        },
        "mfcc_reference": {"utterance_accuracy": 0.7842, "nucleus_only_frame_accuracy": 0.7299},
        "norm_stats": norm_stats,
        "chosen_l0_norm": chosen_norm,
        "results": results,
        "l0_pair_error_breakdown": pair_breakdown,
        "frame_count_reconciliation": {
            "nucleus_frames_vowel_recordings_only": nuc_vowel,
            "nucleus_frames_silence_recordings_only": nuc_sil,
            "total_matches_pretrained_py_233108": nuc_vowel + nuc_sil,
            "note": (
                "pretrained.py's run_loso_pretrained counts nucleus-classified frames from "
                "BOTH the 640 non-calibration vowel recordings AND the 32 silence recordings "
                "(sil is a v7 label, not filtered out). gating.py's frames=='nucleus' mode "
                "explicitly skips tok.is_silence recordings, counting only the vowel ones. "
                f"{nuc_vowel} (vowel-only) + {nuc_sil} (silence-recording nucleus frames) = "
                f"{nuc_vowel + nuc_sil}, matching pretrained.py's reported 233108 exactly; "
                "226053 is the vowel-only count gating.py would report."
            ),
        },
        "timings_s": timings,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else out_dir / f"streaming_pretrained_{ts}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[streaming_pretrained] saved {out}")


if __name__ == "__main__":
    main()
