"""python -m recognizer.speaker_ref --data ../voice_collector/data

MEASUREMENT EXPERIMENT, NOT PRODUCTION CODE. CPU-only (cached features + sklearn); never
imports torch and never touches the encoder/GPU -- reuses, unmodified, the existing
streaming_pretrained.py L=0/per_window ("L0_normi") cache via ou_specialist.load_cached_speaker_features,
exactly as ou_specialist.py itself does.

Question: at the exhibition, each visitor gives exactly one calibration utterance (a normal-
pitch "a"). Today it is used only to set an energy reference (streaming.calibration_ref_rms).
Does the PRETRAINED EMBEDDING of that calibration "a" -- the same frozen wav2vec2-large-xlsr-
korean layer-12 features used everywhere else in this project, read out through the same
causal L=0/per_window path -- carry usable information for comparing against the visitor's
later frames? Four hand-crafted attempts at speaker normalization from this calibration
recording (mean shift, concatenation, CMVN, LPC formant normalization) already failed on MFCC
features; this asks whether a LEARNED comparison in a LEARNED space behaves differently.

Per speaker: calib_emb = mean layer-12 embedding over the nucleus-classified frames (same
nucleus.classify_frames mask used for label_policy="nucleus" training labels) of that
speaker's own calibration recording. 1024-dim. Computed once per speaker (not fold-dependent --
it is intrinsic to that speaker's own recording, exactly as it would be computed once at the
exhibition).

Six variants, all 32-fold LOSO (never LOTO):
  A. LDA, frame only                              [1024-dim] -- regression check, must
                                                                   reproduce 0.8676 utterance acc.
  B. LDA, concat [frame_emb, calib_emb]            [2048-dim]
  C. LDA, diff   frame_emb - calib_emb             [1024-dim]
  D. LDA, concat [frame_emb, frame_emb-calib_emb]  [2048-dim]
  E. MLP, frame only                               [1024-dim] -- THE CONTROL. Without this,
                                                                   a win for F is uninterpretable
                                                                   (calibration info helping vs.
                                                                   MLP-beats-LDA).
  F. MLP, concat [frame_emb, calib_emb]            [2048-dim] -- the actual test; F vs E (not
                                                                   F vs A) is the comparison that
                                                                   answers the question.

A-D reuse VowelModel (dimension-agnostic sklearn LDA) with the SAME per-gender-head / nucleus-
label-policy protocol as pretrained.run_loso_pretrained / ou_specialist's main model, so A is
mechanically identical to the reference baseline when variant="frame" -- just generalized over
the feature transform. E/F use a single pooled MLP per fold (no gender head), mirroring
ou_specialist.py's o/u-specialist MLP_PARAMS exactly (that is the only precedent for an MLP on
this feature space in this repo) -- now 8-class instead of 2-class. Both LDA and MLP predictions
are routed through pretrained.pretrained_frame_predictions (same causal STABLE_FRAMES posterior
smoothing, same utterance-majority-vote) so every variant is scored identically apart from
model/feature; for MLP this needs a tiny adapter (_MLPHead) exposing the same
.predict_proba(X, gender=None) -> (classes, probs) interface VowelModel exposes.

Known structural expectations (report honestly, do not tune to beat them):
  - B: a speaker-constant feature only adds a speaker-dependent BIAS to a linear discriminant;
    LDA fits that coefficient globally and cannot express per-speaker boundary adaptation from it.
    Expected ~no change from A.
  - C: mathematically the same operation as the "mean shift" normalization already falsified on
    MFCC features, just in wav2vec2 space. Expected ~no change from A.
  - E vs F is the only comparison that can actually answer the question.

Time budget: MLP settings are far more expensive at 2048-dim (variant F) than 1024-dim (E) --
empirically ~3x per-fold fit time. The task caps 3-seed E+F at ~60 minutes; this module times
the first seed (seed 0) for both E and F, then adaptively decides whether a 2nd/3rd seed pair
fits in that budget (see `decide_seed_plan`), exactly per the task's fallback ladder: 3 seeds if
it fits, else 2, else stop at 1 and say the seed comparison is incomplete. Fold count is NEVER
reduced for any variant.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import dataset, gating
from .model import VowelModel
from .ou_specialist import (
    Accumulator,
    CACHE_ROOT,
    CONDITION_KEY,
    MLP_PARAMS as _OU_MLP_PARAMS,
    load_cached_speaker_features,
)
from .pretrained import pretrained_frame_predictions
from .streaming_pretrained import FEAT_KEY

VOWEL_SET = "v7"
LABEL_POLICY = "nucleus"
LDA_HEAD = "gender"  # matches the established 0.8676 baseline's protocol, for A-D

MLP_PARAMS = dict(_OU_MLP_PARAMS)  # random_state overridden per seed below
SEED_POOL = [0, 1, 2]
EF_TIME_BUDGET_S = 60 * 60  # task's ~60-minute cap, applied to the E+F stage only

REFERENCE_UTT_ACC = 0.8676  # streaming_pretrained.py L0_normi, task-stated reference

CONFUSABLE_PAIRS = gating.CONFUSABLE_PAIRS  # {o,u} {a,eo} {eu,u} {e,eu}


# -- calibration embeddings ------------------------------------------------------------------------


def compute_calib_embeddings(speaker_feats: dict) -> dict[str, np.ndarray]:
    """Per speaker: mean layer-12 embedding over the nucleus-classified frames of that speaker's
    OWN calibration ("normal pitch a") recording. nucleus.classify_frames' fallback guarantees at
    least one frame is always classified "nucleus", so this never degenerates to an empty mean."""
    out = {}
    for spk_id, feats in speaker_feats.items():
        calib_idx = None
        for idx, (tok, _feat_by_layer) in enumerate(feats.tokens_feats):
            if tok.is_calibration:
                calib_idx = idx
                break
        if calib_idx is None:
            raise ValueError(f"speaker {spk_id}: no calibration token in cached features")
        _tok, feat_by_layer = feats.tokens_feats[calib_idx]
        X = feat_by_layer[FEAT_KEY]
        frame_cls = feats.frame_classes[calib_idx]
        if len(frame_cls) != X.shape[0]:
            raise RuntimeError(f"speaker {spk_id}: calib frame_classes/feat length mismatch")
        nuc_mask = frame_cls == "nucleus"
        if not np.any(nuc_mask):  # should be unreachable given nucleus.py's fallback guard
            nuc_mask = np.ones(X.shape[0], dtype=bool)
        out[spk_id] = X[nuc_mask].mean(axis=0).astype(np.float32)
    return out


# -- feature transform ------------------------------------------------------------------------


def transform(X: np.ndarray, calib_vec: np.ndarray, variant: str) -> np.ndarray:
    if variant == "frame":
        return X
    calib_tile = np.broadcast_to(calib_vec, (X.shape[0], calib_vec.shape[0]))
    if variant == "concat":
        return np.concatenate([X, calib_tile], axis=1)
    if variant == "diff":
        return X - calib_tile
    if variant == "concat_diff":
        return np.concatenate([X, X - calib_tile], axis=1)
    raise ValueError(f"unknown variant: {variant!r}")


VARIANT_DIM_MULT = {"frame": 1, "concat": 2, "diff": 1, "concat_diff": 2}


# -- pair-error bookkeeping (same convention as ou_specialist.pair_breakdown_from_confusion) --------


def pair_breakdown_from_confusion(conf: dict) -> dict:
    total_errors = 0
    for t, preds in conf.items():
        for p, n in preds.items():
            if p != t:
                total_errors += n
    by_pair = {}
    for pair in sorted(CONFUSABLE_PAIRS, key=lambda s: sorted(s)):
        a, b = sorted(pair)
        cnt = conf.get(a, {}).get(b, 0) + conf.get(b, {}).get(a, 0)
        by_pair[f"{a}-{b}"] = cnt
    return {
        "n_errors": total_errors,
        "by_pair_counts": by_pair,
        "by_pair_share_of_all_errors": {
            k: (v / total_errors if total_errors else None) for k, v in by_pair.items()
        },
    }


def _variant_report(acc: Accumulator, dt: float, extra: dict | None = None) -> dict:
    conf = acc.confusion_dict()
    pb = pair_breakdown_from_confusion(conf)
    ou_err = acc.ou_error_count()
    out = {
        **acc.summary(),
        "ou_error_count": ou_err,
        "ou_error_share_of_all_errors": (ou_err / pb["n_errors"] if pb["n_errors"] else None),
        "pair_error_breakdown": pb,
        "fold_seconds_total": dt,
    }
    if extra:
        out.update(extra)
    return out


# -- LDA variants (A-D) ------------------------------------------------------------------------


def run_variant_lda(
    speaker_feats: dict, calib_embs: dict[str, np.ndarray], variant: str,
    vowel_set: str = VOWEL_SET, head: str = LDA_HEAD, label_policy: str = LABEL_POLICY,
) -> tuple[Accumulator, float]:
    labels = dataset.vowel_set_labels(vowel_set)
    acc = Accumulator()
    t_start = time.time()

    for held_out_id, held_out in speaker_feats.items():
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        X_all, y_all = [], []
        X_gender, y_gender = [], []
        for s in train_speakers:
            X, y = s.stacked(FEAT_KEY, vowel_set, include_calibration=True, label_policy=label_policy)
            if X.shape[0] == 0:
                continue
            Xt = transform(X, calib_embs[s.speaker_id], variant)
            X_all.append(Xt)
            y_all.append(y)
            if head == "gender" and s.gender == held_out.gender:
                X_gender.append(Xt)
                y_gender.append(y)

        model_obj = VowelModel(vowel_set=vowel_set, feature_dim=X_all[0].shape[1])
        model_obj.fit_head("all", np.concatenate(X_all), np.concatenate(y_all))
        if head == "gender" and X_gender and len(set(np.concatenate(y_gender).tolist())) >= 2:
            model_obj.fit_head(held_out.gender, np.concatenate(X_gender), np.concatenate(y_gender))

        for idx, (tok, feat_by_layer) in enumerate(held_out.tokens_feats):
            if tok.is_calibration or tok.label not in labels:
                continue
            X_layer = feat_by_layer[FEAT_KEY]
            Xt = transform(X_layer, calib_embs[held_out_id], variant)
            gender_arg = held_out.gender if head == "gender" else None
            results = pretrained_frame_predictions(Xt, model_obj, gender_arg)
            if not results:
                continue
            final_pred = np.array([r["vowel"] for r in results], dtype=object)
            frame_cls = held_out.frame_classes[idx]
            acc.add_token(tok.label, frame_cls, final_pred, None)

    return acc, time.time() - t_start


# -- MLP variants (E, F) ------------------------------------------------------------------------


class _MLPHead:
    """Adapter so an MLPClassifier+StandardScaler exposes VowelModel's
    .predict_proba(X, gender=None) -> (classes, probs) interface, letting both LDA and MLP
    variants share pretrained.pretrained_frame_predictions' causal smoothing/voting unmodified."""

    def __init__(self, clf, scaler, classes: list[str]):
        self.clf = clf
        self.scaler = scaler
        self.classes = classes

    def predict_proba(self, X: np.ndarray, gender: str | None = None):
        Xs = self.scaler.transform(X)
        return self.classes, self.clf.predict_proba(Xs)


def run_variant_mlp(
    speaker_feats: dict, calib_embs: dict[str, np.ndarray], variant: str, seed: int,
    vowel_set: str = VOWEL_SET, label_policy: str = LABEL_POLICY,
) -> tuple[Accumulator, float]:
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    labels = dataset.vowel_set_labels(vowel_set)
    acc = Accumulator()
    t_start = time.time()

    for held_out_id, held_out in speaker_feats.items():
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        X_all, y_all = [], []
        for s in train_speakers:
            X, y = s.stacked(FEAT_KEY, vowel_set, include_calibration=True, label_policy=label_policy)
            if X.shape[0] == 0:
                continue
            X_all.append(transform(X, calib_embs[s.speaker_id], variant))
            y_all.append(y)
        Xtr = np.concatenate(X_all)
        ytr = np.concatenate(y_all)

        scaler = StandardScaler().fit(Xtr)
        params = dict(MLP_PARAMS)
        params["random_state"] = seed
        clf = MLPClassifier(**params)
        clf.fit(scaler.transform(Xtr), ytr)
        head_obj = _MLPHead(clf, scaler, [str(c) for c in clf.classes_])

        for idx, (tok, feat_by_layer) in enumerate(held_out.tokens_feats):
            if tok.is_calibration or tok.label not in labels:
                continue
            X_layer = feat_by_layer[FEAT_KEY]
            Xt = transform(X_layer, calib_embs[held_out_id], variant)
            results = pretrained_frame_predictions(Xt, head_obj, None)
            if not results:
                continue
            final_pred = np.array([r["vowel"] for r in results], dtype=object)
            frame_cls = held_out.frame_classes[idx]
            acc.add_token(tok.label, frame_cls, final_pred, None)

    return acc, time.time() - t_start


# -- seed-plan decision (time budget) ------------------------------------------------------------


def decide_seed_plan(seed0_ef_seconds: float, budget_s: float = EF_TIME_BUDGET_S) -> dict:
    """Per task's fallback ladder, applied to the E+F stage only (A-D already ran by this point):
    3 seeds if projected 3x fits the budget, else 2 if projected 2x fits, else stop at 1."""
    if 3 * seed0_ef_seconds <= budget_s:
        return {"n_seeds": 3, "seeds": [0, 1, 2], "reason": "3x seed-0 time fits ~60min budget"}
    if 2 * seed0_ef_seconds <= budget_s:
        return {"n_seeds": 2, "seeds": [0, 1], "reason": "3 seeds would exceed ~60min; 2 fits"}
    return {
        "n_seeds": 1, "seeds": [0],
        "reason": (
            f"2 seeds (~{2 * seed0_ef_seconds:.0f}s) would exceed ~60min budget "
            f"({budget_s:.0f}s); stopping at 1 seed. Seed-sensitivity comparison is INCOMPLETE."
        ),
    }


# -- CLI ------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cache_root = Path(args.cache_root)

    print(f"[speaker_ref] loading cached L0 per_window features (condition={CONDITION_KEY}, "
          f"CPU-only, no GPU/encoder)...")
    t0 = time.time()
    speaker_feats = load_cached_speaker_features(args.data, cache_root=cache_root)
    print(f"[speaker_ref] loaded {len(speaker_feats)} speakers in {time.time() - t0:.1f}s")

    print("[speaker_ref] computing per-speaker calibration embeddings...")
    t0 = time.time()
    calib_embs = compute_calib_embeddings(speaker_feats)
    print(f"[speaker_ref] {len(calib_embs)} calibration embeddings in {time.time() - t0:.1f}s")

    timings = {}
    variants_report = {}

    # -- A-D: LDA variants (fast, decide B/C/D on their own) --
    lda_variants = [
        ("A_lda_frame", "frame"),
        ("B_lda_concat", "concat"),
        ("C_lda_diff", "diff"),
        ("D_lda_concat_diff", "concat_diff"),
    ]
    for key, variant in lda_variants:
        print(f"[speaker_ref] running {key} (variant={variant}, LDA, head=gender)...")
        acc, dt = run_variant_lda(speaker_feats, calib_embs, variant)
        timings[key] = dt
        rep = _variant_report(acc, dt, extra={"variant": variant, "classifier": "lda",
                                               "feature_dim": 1024 * VARIANT_DIM_MULT[variant]})
        variants_report[key] = rep
        print(f"[speaker_ref] {key}: utt_acc={rep['utterance_accuracy']:.4f} "
              f"nuc_acc={rep['nucleus_only_frame_accuracy']:.4f} ou_errors={rep['ou_error_count']} "
              f"({dt:.1f}s)")

    regression_check = {
        "target_utterance_accuracy": REFERENCE_UTT_ACC,
        "actual_utterance_accuracy": variants_report["A_lda_frame"]["utterance_accuracy"],
        "passed": abs(variants_report["A_lda_frame"]["utterance_accuracy"] - REFERENCE_UTT_ACC) < 0.01,
    }
    print(f"[speaker_ref] regression check (A vs {REFERENCE_UTT_ACC}): {regression_check}")

    # -- E, F: MLP variants, seed 0 first, then adaptively decide seed count --
    mlp_variants = [("E_mlp_frame", "frame"), ("F_mlp_concat", "concat")]
    mlp_seed_results: dict[str, dict[int, dict]] = {k: {} for k, _ in mlp_variants}

    print("[speaker_ref] running E/F seed 0 to measure per-seed cost before committing to more seeds...")
    t_seed0 = time.time()
    for key, variant in mlp_variants:
        print(f"[speaker_ref] running {key} (variant={variant}, MLP, seed=0, no gender head)...")
        acc, dt = run_variant_mlp(speaker_feats, calib_embs, variant, seed=0)
        timings[f"{key}_seed0"] = dt
        rep = _variant_report(acc, dt, extra={"variant": variant, "classifier": "mlp", "seed": 0,
                                               "feature_dim": 1024 * VARIANT_DIM_MULT[variant]})
        mlp_seed_results[key][0] = rep
        print(f"[speaker_ref] {key} seed=0: utt_acc={rep['utterance_accuracy']:.4f} "
              f"nuc_acc={rep['nucleus_only_frame_accuracy']:.4f} ou_errors={rep['ou_error_count']} "
              f"({dt:.1f}s)")
    seed0_ef_seconds = time.time() - t_seed0
    seed_plan = decide_seed_plan(seed0_ef_seconds)
    seed_plan["seed0_ef_seconds_measured"] = seed0_ef_seconds
    print(f"[speaker_ref] seed plan decision: {seed_plan}")

    for seed in seed_plan["seeds"][1:]:
        for key, variant in mlp_variants:
            print(f"[speaker_ref] running {key} (variant={variant}, MLP, seed={seed})...")
            acc, dt = run_variant_mlp(speaker_feats, calib_embs, variant, seed=seed)
            timings[f"{key}_seed{seed}"] = dt
            rep = _variant_report(acc, dt, extra={"variant": variant, "classifier": "mlp", "seed": seed,
                                                   "feature_dim": 1024 * VARIANT_DIM_MULT[variant]})
            mlp_seed_results[key][seed] = rep
            print(f"[speaker_ref] {key} seed={seed}: utt_acc={rep['utterance_accuracy']:.4f} "
                  f"nuc_acc={rep['nucleus_only_frame_accuracy']:.4f} ou_errors={rep['ou_error_count']} "
                  f"({dt:.1f}s)")

    for key, _variant in mlp_variants:
        seeds_run = sorted(mlp_seed_results[key].keys())
        utt_accs = [mlp_seed_results[key][s]["utterance_accuracy"] for s in seeds_run]
        nuc_accs = [mlp_seed_results[key][s]["nucleus_only_frame_accuracy"] for s in seeds_run]
        ou_errs = [mlp_seed_results[key][s]["ou_error_count"] for s in seeds_run]
        variants_report[key] = {
            "per_seed": {str(s): mlp_seed_results[key][s] for s in seeds_run},
            "seeds_run": seeds_run,
            "utterance_accuracy_mean": float(np.mean(utt_accs)),
            "utterance_accuracy_range": float(max(utt_accs) - min(utt_accs)) if len(utt_accs) > 1 else 0.0,
            "nucleus_only_frame_accuracy_mean": float(np.mean(nuc_accs)),
            "nucleus_only_frame_accuracy_range": float(max(nuc_accs) - min(nuc_accs)) if len(nuc_accs) > 1 else 0.0,
            "ou_error_count_mean": float(np.mean(ou_errs)),
            "ou_error_count_range": float(max(ou_errs) - min(ou_errs)) if len(ou_errs) > 1 else 0.0,
        }

    e_rep, f_rep = variants_report["E_mlp_frame"], variants_report["F_mlp_concat"]
    f_vs_e = {
        "note": "THE comparison that answers the question (not F vs A).",
        "E_utterance_accuracy_mean": e_rep["utterance_accuracy_mean"],
        "F_utterance_accuracy_mean": f_rep["utterance_accuracy_mean"],
        "delta_utterance_accuracy_F_minus_E": (
            f_rep["utterance_accuracy_mean"] - e_rep["utterance_accuracy_mean"]
        ),
        "E_nucleus_frame_accuracy_mean": e_rep["nucleus_only_frame_accuracy_mean"],
        "F_nucleus_frame_accuracy_mean": f_rep["nucleus_only_frame_accuracy_mean"],
        "delta_nucleus_frame_accuracy_F_minus_E": (
            f_rep["nucleus_only_frame_accuracy_mean"] - e_rep["nucleus_only_frame_accuracy_mean"]
        ),
        "E_ou_error_count_mean": e_rep["ou_error_count_mean"],
        "F_ou_error_count_mean": f_rep["ou_error_count_mean"],
        "delta_ou_error_count_F_minus_E": f_rep["ou_error_count_mean"] - e_rep["ou_error_count_mean"],
        "seed_comparison_complete": len(seed_plan["seeds"]) >= 3,
        "n_seeds_used": len(seed_plan["seeds"]),
    }

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "condition": {
            "model": "kresnik/wav2vec2-large-xlsr-korean", "layer": 12,
            "window": "L=0 causal 800ms, per_window norm (L0_normi, deployable)",
            "vowel_set": VOWEL_SET, "label_policy": LABEL_POLICY,
            "lda_head": LDA_HEAD, "mlp_head": "none (pooled, mirrors ou_specialist precedent)",
        },
        "reference_deployable_config_utterance_accuracy": REFERENCE_UTT_ACC,
        "n_speakers": len(speaker_feats),
        "mlp_params": MLP_PARAMS,
        "regression_check": regression_check,
        "seed_plan": seed_plan,
        "variants": variants_report,
        "f_vs_e_comparison": f_vs_e,
        "timings_s": timings,
    }

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else out_dir / f"speaker_ref_{ts}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[speaker_ref] saved {out}")


if __name__ == "__main__":
    main()
