"""python -m recognizer.pretrained --data ../voice_collector/data --layers 8,12,16,20,24

DECISIVE GO/NO-GO EXPERIMENT, NOT PRODUCTION CODE.

Question: do frozen pretrained wav2vec2 representations separate Korean vowels better
than this project's MFCC(c1-c12)+relative-energy features, under the exact same LOSO
protocol? If not, the "speaker-invariance from pretraining" direction is dead and the
streaming/windowing engineering work that would normally follow is skipped entirely.

Deliberately out of scope (do not add): causal/streaming windowed inference. Every
recording gets ONE bidirectional forward pass over the whole waveform, which is an
UPPER BOUND on what any causal/windowed version could achieve. All numbers from this
module must be reported as that upper bound, never as a deployable figure.

Pipeline, matched to the rest of the project wherever it matters for a fair comparison:
  1. energy relativization: wav /= speaker's ref_rms (streaming.calibration_ref_rms),
     exactly as pipeline.build_speaker_features does for MFCC.
  2. resample 48kHz -> 16kHz via scipy.signal.resample_poly(wav, 1, 3) (exact 3:1 ratio).
  3. one forward pass through a frozen pretrained wav2vec2 encoder with
     output_hidden_states=True; keep several hidden_states layers per call.
  4. nearest-neighbour upsample each layer's ~20ms-per-frame output onto this project's
     10ms grid (features.frame_signal(wav_48k).shape[0] frames), so the resulting
     (T, hidden) array lines up 1:1 with MFCC's (T, N_MFCC+1) and with
     nucleus.classify_frames(wav)'s per-frame labels.
  5. cache every (recording, layer) to disk as float16 .npz so the 32-fold LOSO sweep
     never re-runs the encoder.
  6. LOSO evaluation re-implements evaluate.run_loso's protocol frame-for-frame (same
     per-gender heads, same label_policy="nucleus" training labels, same
     utterance-majority-vote and nucleus-restricted-frame-accuracy metrics, same
     confusable-pair bookkeeping via gating.FrameArrays/pair_error_share_breakdown) but
     reads features from the cache instead of recomputing MFCC from the waveform, since
     streaming.batch_proba is hardwired to MFCC. model.py is not modified; VowelModel is
     used exactly as-is (dimension-agnostic sklearn LDA + softmax).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from . import config, dataset, features, gating, nucleus
from .model import VowelModel
from .pipeline import load_wav_mono
from .streaming import calibration_ref_rms, utterance_vote

_EPS = 1e-10

# -- model registry ------------------------------------------------------------------------------

# Preference order per task: Korean-ASR-finetuned wav2vec2 first, else multilingual XLS-R,
# else plain English wav2vec2-base. Each entry declares its own layer count/hidden size so
# we never guess; those come from the loaded HF config instead and are cross-checked.
MODEL_CANDIDATES = [
    "kresnik/wav2vec2-large-xlsr-korean",
    "facebook/wav2vec2-xls-r-300m",
    "facebook/wav2vec2-base",
]

CACHE_ROOT = Path(".cache/pretrained")


def _model_slug(model_name: str) -> str:
    return model_name.replace("/", "__")


def layers_for_model(num_hidden_layers: int) -> list[int]:
    """Task's prescribed sweep: 5 evenly-spaced layers, scaled to the model's depth."""
    if num_hidden_layers == 24:
        return [8, 12, 16, 20, 24]
    if num_hidden_layers == 12:
        return [4, 6, 8, 10, 12]
    # fallback: same 1/3,1/2,2/3,5/6,1 proportions, rounded, deduplicated, sorted.
    fracs = [1 / 3, 1 / 2, 2 / 3, 5 / 6, 1.0]
    out = sorted({max(1, round(num_hidden_layers * f)) for f in fracs})
    return out


# -- encoder loading / download ------------------------------------------------------------------


def load_encoder(model_name: str, device: str = "cuda"):
    """Returns (feature_extractor, model, info). Raises on network/download failure --
    caller must stop and report, never fall back to a randomly-initialized model."""
    from transformers import AutoFeatureExtractor, AutoModel

    fe = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(device)
    cfg = model.config
    info = {
        "model_name": model_name,
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "hidden_size": int(cfg.hidden_size),
        "do_normalize": bool(getattr(fe, "do_normalize", True)),
    }
    return fe, model, info


def pick_and_load_model(device: str = "cuda"):
    """Tries MODEL_CANDIDATES in order; returns (fe, model, info) for the first that loads.
    Re-raises the last error if every candidate fails (network blocked etc.) -- the caller
    is expected to stop and report this clearly rather than substitute anything."""
    last_err = None
    for name in MODEL_CANDIDATES:
        try:
            return load_encoder(name, device=device)
        except Exception as e:  # noqa: BLE001 -- intentionally broad: network/HF errors vary
            last_err = e
            print(f"[pretrained] could not load {name!r}: {e!r}")
    raise RuntimeError(
        f"all candidate models failed to load: {MODEL_CANDIDATES}. "
        f"Last error: {last_err!r}. Network/download appears blocked -- stopping, "
        f"NOT substituting a randomly-initialized model."
    ) from last_err


# -- feature extraction ------------------------------------------------------------------------------


def resample_48k_to_16k(wav48: np.ndarray) -> np.ndarray:
    """Exactly 3:1 downsample (48000/16000 == 3). Single documented method, used everywhere."""
    return resample_poly(np.asarray(wav48, dtype=np.float64), up=1, down=3)


def upsample_nn(arr: np.ndarray, n_target: int) -> np.ndarray:
    """Nearest-neighbour stretch of a (n_src, D) array onto n_target rows.

    Maps target index j to source index round(j * (n_src-1) / (n_target-1)) -- i.e. a
    linear index scaling that pins both endpoints (first/last target frame <-> first/last
    source frame) rather than trying to reproduce the model's exact conv-stride sample
    offsets. This sidesteps the off-by-one arithmetic of wav2vec2's 7-layer conv stack
    (kernel/stride rounding) and the project's own 25ms/10ms framing by construction: the
    output is ALWAYS exactly n_target rows long, for any n_src >= 1.
    """
    n_src = arr.shape[0]
    if n_target == 0:
        return np.zeros((0, arr.shape[1]), dtype=arr.dtype)
    if n_src == 0:
        return np.zeros((n_target, arr.shape[1]), dtype=arr.dtype)
    if n_src == 1:
        return np.repeat(arr, n_target, axis=0)
    src_idx = np.round(np.linspace(0, n_src - 1, n_target)).astype(np.int64)
    return arr[src_idx]


def target_frame_count(wav48: np.ndarray) -> int:
    """Authoritative frame count for this recording on the project's 10ms grid -- identical
    formula/call to features.frame_signal, so lengths always match the MFCC path and
    nucleus.classify_frames exactly."""
    return features.frame_signal(wav48).shape[0]


def extract_layers_for_wav(
    wav48: np.ndarray,
    ref_rms: float,
    fe,
    model,
    device: str,
    layers: list[int],
) -> dict[int, np.ndarray]:
    """One forward pass -> dict layer -> (n_target, hidden) float32 array, upsampled onto
    this recording's 10ms grid. layers are 1-indexed transformer-layer outputs (hidden_states[L])."""
    import torch

    n_target = target_frame_count(wav48)
    if n_target == 0:
        hidden = model.config.hidden_size
        return {L: np.zeros((0, hidden), dtype=np.float32) for L in layers}

    ref = max(float(ref_rms), _EPS)
    wav_scaled = np.asarray(wav48, dtype=np.float64) / ref
    wav16 = resample_48k_to_16k(wav_scaled).astype(np.float32)

    inputs = fe(wav16, sampling_rate=16000, return_tensors="pt")
    input_values = inputs["input_values"].to(device)

    with torch.no_grad():
        out = model(input_values, output_hidden_states=True)

    result = {}
    for L in layers:
        hs = out.hidden_states[L][0].detach().to(torch.float32).cpu().numpy()  # (n_src, hidden)
        result[L] = upsample_nn(hs, n_target)
    return result


# -- caching ------------------------------------------------------------------------------


def _cache_path(cache_root: Path, model_slug: str, speaker_id: str, wav_path: Path) -> Path:
    return cache_root / model_slug / speaker_id / f"{wav_path.stem}.npz"


def extract_and_cache_token(
    tok,
    ref_rms: float,
    fe,
    model,
    device: str,
    layers: list[int],
    cache_root: Path,
    model_slug: str,
) -> dict[int, np.ndarray]:
    path = _cache_path(cache_root, model_slug, tok.speaker_id, tok.wav_path)
    needed_keys = {f"layer_{L}" for L in layers}
    if path.exists():
        with np.load(path) as npz:
            if needed_keys.issubset(set(npz.files)):
                return {L: npz[f"layer_{L}"].astype(np.float32) for L in layers}

    wav48 = load_wav_mono(tok.wav_path)
    feats = extract_layers_for_wav(wav48, ref_rms, fe, model, device, layers)

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"layer_{L}": feats[L].astype(np.float16) for L in layers}
    np.savez(path, **payload)
    return feats


class PretrainedSpeakerFeatures:
    """Per-speaker container mirroring pipeline.SpeakerFeatures, but tokens_feats values are
    dict[layer -> (T, hidden) float32] instead of a single MFCC feat array."""

    def __init__(self, speaker_id, gender, ref_rms, tokens_feats, frame_classes):
        self.speaker_id = speaker_id
        self.gender = gender
        self.ref_rms = ref_rms
        self.tokens_feats = tokens_feats  # list of (Token, {layer: (T,hidden) array})
        self.frame_classes = frame_classes  # list aligned with tokens_feats

    def stacked(
        self,
        layer: int,
        vowel_set: str,
        include_calibration: bool,
        label_policy: str = "nucleus",
        exclude_qc_failed: bool = False,
    ):
        """Same semantics as pipeline.SpeakerFeatures.stacked, specialized to one layer.
        exclude_qc_failed affects TRAINING DATA ONLY and defaults to off (see
        pipeline.SpeakerFeatures.stacked for the full explanation)."""
        if label_policy not in ("whole", "nucleus"):
            raise ValueError(f"unknown label_policy: {label_policy!r}")
        labels = set(dataset.vowel_set_labels(vowel_set))
        X_parts, y_parts = [], []
        for idx, (tok, feat_by_layer) in enumerate(self.tokens_feats):
            if tok.label not in labels:
                continue
            if tok.is_calibration and not include_calibration:
                continue
            if exclude_qc_failed and not tok.qc_passed:
                continue
            feat = feat_by_layer[layer]

            if label_policy == "whole" or tok.is_silence:
                X_parts.append(feat)
                y_parts.append(np.full(feat.shape[0], tok.label))
                continue

            frame_cls = self.frame_classes[idx]
            nucleus_mask = frame_cls == "nucleus"
            silence_mask = frame_cls == "silence"
            if np.any(nucleus_mask):
                X_parts.append(feat[nucleus_mask])
                y_parts.append(np.full(int(nucleus_mask.sum()), tok.label))
            if np.any(silence_mask):
                X_parts.append(feat[silence_mask])
                y_parts.append(np.full(int(silence_mask.sum()), config.SILENCE_LABEL))

        if not X_parts:
            return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=object)
        return np.concatenate(X_parts), np.concatenate(y_parts)


def build_all_speaker_pretrained_features(
    data_dir,
    layers: list[int],
    fe,
    model,
    device: str,
    model_slug: str,
    cache_root: Path = CACHE_ROOT,
) -> dict[str, PretrainedSpeakerFeatures]:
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
            feats = extract_and_cache_token(t, ref_rms, fe, model, device, layers, cache_root, model_slug)
            tokens_feats.append((t, feats))
            wav = load_wav_mono(t.wav_path)
            frame_classes.append(nucleus.classify_frames(wav))
            n_done += 1

        out[spk_id] = PretrainedSpeakerFeatures(
            speaker_id=spk_id,
            gender=toks[0].gender,
            ref_rms=ref_rms,
            tokens_feats=tokens_feats,
            frame_classes=frame_classes,
        )
    print(f"[pretrained] extracted/cached {n_done} recordings in {time.time() - t0:.1f}s")
    return out


# -- per-token prediction (frozen-feature analogue of streaming.batch_proba) ---------------------


def pretrained_frame_predictions(X_layer: np.ndarray, model_obj: VowelModel, gender: str | None) -> list[dict]:
    """Mirrors streaming.batch_proba's decision rule exactly (same STABLE_FRAMES causal
    posterior smoothing, same top/runner-up bookkeeping) but starting from pretrained
    per-frame features instead of MFCC, since batch_proba recomputes MFCC from a waveform
    and can't be reused unmodified here."""
    if X_layer.shape[0] == 0:
        return []
    classes, raw_probs = model_obj.predict_proba(X_layer, gender=gender)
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
                "runner_up": classes[runner_up[i]],
                "runner_up_conf": float(runner_up_conf[i]),
            }
        )
    return results


# -- LOSO evaluation, mirroring evaluate.run_loso ------------------------------------------------


def run_loso_pretrained(
    speaker_feats: dict[str, PretrainedSpeakerFeatures],
    layer: int,
    vowel_set: str = "v7",
    head: str = "gender",
    label_policy: str = "nucleus",
    collect_pair_recordings: bool = False,
) -> dict:
    labels = dataset.vowel_set_labels(vowel_set)

    frame_correct = frame_total = 0
    utt_correct = utt_total = 0
    nucleus_frame_correct = nucleus_frame_total = 0
    per_class_recall = defaultdict(lambda: [0, 0])
    confusion = defaultdict(Counter)
    per_speaker = {}
    pair_recordings = [] if collect_pair_recordings else None

    for held_out_id, held_out in speaker_feats.items():
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        X_all, y_all = [], []
        X_gender, y_gender = [], []
        for s in train_speakers:
            X, y = s.stacked(layer, vowel_set, include_calibration=True, label_policy=label_policy)
            if X.shape[0] == 0:
                continue
            X_all.append(X)
            y_all.append(y)
            if head == "gender" and s.gender == held_out.gender:
                X_gender.append(X)
                y_gender.append(y)

        model_obj = VowelModel(vowel_set=vowel_set, feature_dim=X_all[0].shape[1])
        model_obj.fit_head("all", np.concatenate(X_all), np.concatenate(y_all))
        if head == "gender" and X_gender and len(set(np.concatenate(y_gender).tolist())) >= 2:
            model_obj.fit_head(held_out.gender, np.concatenate(X_gender), np.concatenate(y_gender))

        spk_frame_correct = spk_frame_total = 0
        spk_utt_correct = spk_utt_total = 0

        for idx, (tok, feat_by_layer) in enumerate(held_out.tokens_feats):
            if tok.is_calibration or tok.label not in labels:
                continue
            X_layer = feat_by_layer[layer]
            gender_arg = held_out.gender if head == "gender" else None
            results = pretrained_frame_predictions(X_layer, model_obj, gender_arg)
            if not results:
                continue

            frame_preds = [r["vowel"] for r in results]
            frame_hits = sum(1 for p in frame_preds if p == tok.label)
            frame_correct += frame_hits
            frame_total += len(frame_preds)
            spk_frame_correct += frame_hits
            spk_frame_total += len(frame_preds)

            frame_cls = held_out.frame_classes[idx]
            if len(frame_cls) == len(frame_preds):
                nuc_mask = frame_cls == "nucleus"
                nucleus_frame_total += int(nuc_mask.sum())
                nucleus_frame_correct += sum(
                    1 for i, p in enumerate(frame_preds) if nuc_mask[i] and p == tok.label
                )
                if collect_pair_recordings and np.any(nuc_mask):
                    keep_idx = np.nonzero(nuc_mask)[0]
                    rec_frames = [
                        {
                            "conf": results[i]["stable_conf"],
                            "margin": results[i]["margin"],
                            "pred": results[i]["vowel"],
                            "runner_up": results[i]["runner_up"],
                        }
                        for i in keep_idx
                    ]
                    pair_recordings.append({"speaker": held_out_id, "true": tok.label, "frames": rec_frames})

            predicted = utterance_vote(results)
            is_correct = predicted == tok.label
            utt_correct += int(is_correct)
            utt_total += 1
            spk_utt_correct += int(is_correct)
            spk_utt_total += 1

            per_class_recall[tok.label][0] += int(is_correct)
            per_class_recall[tok.label][1] += 1
            confusion[tok.label][predicted] += 1

        per_speaker[held_out_id] = {
            "gender": held_out.gender,
            "utterance_accuracy": spk_utt_correct / spk_utt_total if spk_utt_total else None,
            "frame_accuracy": spk_frame_correct / spk_frame_total if spk_frame_total else None,
            "n_utterances": spk_utt_total,
        }

    report = {
        "vowel_set": vowel_set,
        "head": head,
        "label_policy": label_policy,
        "layer": layer,
        "n_speakers": len(speaker_feats),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "utterance_accuracy": utt_correct / utt_total if utt_total else None,
        "frame_accuracy": frame_correct / frame_total if frame_total else None,
        "nucleus_only_frame_accuracy": (
            nucleus_frame_correct / nucleus_frame_total if nucleus_frame_total else None
        ),
        "n_utterances": utt_total,
        "n_frames": frame_total,
        "n_nucleus_frames": nucleus_frame_total,
        "recall_by_class": {c: correct / t for c, (correct, t) in per_class_recall.items()},
        "confusion_matrix": {true: dict(preds) for true, preds in confusion.items()},
        "per_speaker": per_speaker,
    }
    if collect_pair_recordings:
        report["_pair_recordings"] = pair_recordings
    return report


# -- CLI ------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vowel-set", default="v7", choices=["v5", "v7"])
    ap.add_argument("--head", choices=["gender", "all"], default="gender")
    ap.add_argument("--label-policy", choices=["whole", "nucleus"], default="nucleus")
    ap.add_argument("--layers", default=None, help="comma-separated layer indices; default: model-dependent sweep")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cache_root = Path(args.cache_root)

    print("[pretrained] loading encoder...")
    fe, model, info = pick_and_load_model(device=args.device)
    model_slug = _model_slug(info["model_name"])
    print(f"[pretrained] loaded {info['model_name']} "
          f"(layers={info['num_hidden_layers']}, hidden={info['hidden_size']}, "
          f"do_normalize={info['do_normalize']})")

    layers = (
        [int(x) for x in args.layers.split(",")]
        if args.layers
        else layers_for_model(info["num_hidden_layers"])
    )
    print(f"[pretrained] layer sweep: {layers}")

    print("[pretrained] extracting/caching features for all speakers...")
    speaker_feats = build_all_speaker_pretrained_features(
        args.data, layers, fe, model, args.device, model_slug, cache_root
    )

    all_reports = {}
    best_layer, best_utt_acc = None, -1.0
    for L in layers:
        t0 = time.time()
        report = run_loso_pretrained(
            speaker_feats, L, vowel_set=args.vowel_set, head=args.head, label_policy=args.label_policy
        )
        dt = time.time() - t0
        print(
            f"[pretrained] layer {L}: utterance_accuracy={report['utterance_accuracy']:.4f} "
            f"nucleus_only_frame_accuracy={report['nucleus_only_frame_accuracy']:.4f} "
            f"({dt:.1f}s)"
        )
        all_reports[L] = report
        if report["utterance_accuracy"] > best_utt_acc:
            best_utt_acc = report["utterance_accuracy"]
            best_layer = L

    print(f"[pretrained] best layer: {best_layer} (utterance_accuracy={best_utt_acc:.4f})")
    print("[pretrained] re-running best layer with pair-error bookkeeping...")
    best_report = run_loso_pretrained(
        speaker_feats, best_layer, vowel_set=args.vowel_set, head=args.head,
        label_policy=args.label_policy, collect_pair_recordings=True,
    )
    fa = gating.FrameArrays(best_report.pop("_pair_recordings"))
    commit_mask = np.ones(fa.n_total, dtype=bool)
    pair_breakdown = gating.pair_error_share_breakdown(fa, commit_mask)

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary = {
        "model": info,
        "layers_swept": layers,
        "best_layer": best_layer,
        "mfcc_reference": {"utterance_accuracy": 0.7842, "nucleus_only_frame_accuracy": 0.7299},
        "per_layer": {
            str(L): {
                "utterance_accuracy": all_reports[L]["utterance_accuracy"],
                "nucleus_only_frame_accuracy": all_reports[L]["nucleus_only_frame_accuracy"],
                "n_utterances": all_reports[L]["n_utterances"],
                "n_nucleus_frames": all_reports[L]["n_nucleus_frames"],
            }
            for L in layers
        },
        "best_layer_pair_error_breakdown": pair_breakdown,
        "best_layer_confusion_matrix": best_report["confusion_matrix"],
    }

    out = Path(args.out) if args.out else out_dir / f"pretrained_{args.vowel_set}_{ts}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[pretrained] saved {out}")


if __name__ == "__main__":
    main()
