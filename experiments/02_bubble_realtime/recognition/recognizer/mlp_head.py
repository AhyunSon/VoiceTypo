"""python -m recognizer.mlp_head --data ../voice_collector/data

MEASUREMENT EXPERIMENT, NOT PRODUCTION CODE. CPU-only (cached features + sklearn); never
imports torch and never touches the encoder/GPU -- reuses, unmodified, the existing
streaming_pretrained.py L=0/per_window ("L0_normi") cache via
ou_specialist.load_cached_speaker_features, exactly as ou_specialist.py and speaker_ref.py do.

Question: the project's current architecture for the deployable config (frozen wav2vec2-large-
xlsr-korean layer-12 features, strictly causal 800ms window, per_window normalization,
label_policy="nucleus", vowel_set="v7") is a per-fold LDA with per-gender heads PLUS a dedicated
o-vs-u MLP specialist frames get routed to when the main model's top-1 is o or u
(recognizer/ou_specialist.py). That scores 0.8740 utterance / 0.8290 nucleus-frame / 9,507 o-u
errors (3-seed mean; seed 0 alone: 0.8765 / 0.8308 / 9,037).

A single-seed control run in recognizer/speaker_ref.py (variant E_mlp_frame: an 8-class pooled
MLP, NO gender head, no routing) gave 0.8690 / 0.8330 / 8,927 at seed 0 -- matching or beating the
routed architecture on nucleus-frame accuracy and o-u errors. But that run had no gender head,
while the routed architecture does. This module closes that confound and adds seed replication
(a previous MLP spread 0.45pp across seeds; one seed cannot settle this):

  G. 8-class MLP, pooled (no gender head)       -- reproduces speaker_ref's E_mlp_frame control.
                                                    Expected near 0.8690 / 0.8330 / 8,927 at seed 0.
  H. 8-class MLP, per-gender heads              -- same as G but fits a separate MLP per gender on
                                                    same-gender training speakers only, and predicts
                                                    the held-out speaker with their matching gender's
                                                    head -- mirrors evaluate.py's head="gender" path
                                                    (VowelModel.fit_head(gender, ...) / predict_proba
                                                    (X, gender=...)), now for an MLP instead of LDA.
                                                    THIS is the apples-to-apples comparison against
                                                    the routed architecture.

Each variant run at seeds 0, 1, 2 (budget permitting; see decide_seed_plan). LOSO DISCIPLINE: all
32 folds, every fold's model(s) fit using ONLY the 31 non-held-out speakers (and, for H, only the
same-gender subset of those 31 for each gender's head) -- the held-out speaker is never touched
during training or model selection.

Reuses unmodified: ou_specialist.load_cached_speaker_features / CACHE_ROOT / CONDITION_KEY /
MLP_PARAMS, speaker_ref._MLPHead (predict_proba adapter so an MLPClassifier+StandardScaler can be
scored through pretrained.pretrained_frame_predictions' causal STABLE_FRAMES smoothing + utterance
vote, exactly like every other variant in this project), streaming.utterance_vote, dataset,
nucleus. No existing module is modified; this file only adds new code.
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json

import numpy as np

from . import config, dataset, gating
from .ou_specialist import (
    Accumulator,
    CACHE_ROOT,
    CONDITION_KEY,
    MLP_PARAMS as _REFERENCE_MLP_PARAMS,
    load_cached_speaker_features,
)
from .pretrained import pretrained_frame_predictions
from .speaker_ref import _MLPHead
from .streaming import utterance_vote
from .streaming_pretrained import FEAT_KEY

VOWEL_SET = "v7"
LABEL_POLICY = "nucleus"

MLP_PARAMS = dict(_REFERENCE_MLP_PARAMS)  # hidden_layer_sizes=(64,), relu, alpha=1e-3,
# early_stopping=True, validation_fraction=0.15, n_iter_no_change=10, max_iter=300 -- matches
# ou_specialist.py's MLP specialist exactly, per the task's precedent. random_state overridden
# per seed below.

SEED_POOL = [0, 1, 2]
TOTAL_TIME_BUDGET_S = 2.5 * 60 * 60  # ~2.5h ceiling for the full 6-run sweep (task's fallback)

CONFUSABLE_PAIRS = gating.CONFUSABLE_PAIRS  # {o,u} {a,eo} {eu,u} {e,eu}

ROUTED_ARCHITECTURE_REFERENCE = {
    "note": "recognizer/ou_specialist.py's gender-head LDA + routed o/u MLP specialist, 3-seed mean "
            "(seed 0 alone: 0.8765 utt / 0.8308 nuc / 9037 o-u errors). Given by the task, not "
            "recomputed here.",
    "utterance_accuracy_mean": 0.8740,
    "nucleus_only_frame_accuracy_mean": 0.8290,
    "ou_error_count_mean": 9507,
}

CONTROL_REFERENCE_SEED0 = {
    "note": "recognizer/speaker_ref.py variant E_mlp_frame, seed 0 (pooled 8-class MLP, no gender "
            "head, no routing) -- the run variant G should reproduce.",
    "utterance_accuracy": 0.8690,
    "nucleus_only_frame_accuracy": 0.8330,
    "ou_error_count": 8927,
}


# -- per-class utterance recall (needed for the sil-recall check; Accumulator doesn't track it) ----


class RecallAccumulator(Accumulator):
    """Accumulator plus per-true-label utterance recall, so the sil recall check doesn't require
    a second pass over the data."""

    def __init__(self):
        super().__init__()
        self.utt_by_class = defaultdict(lambda: [0, 0])  # true_label -> [correct, total]

    def add_token(self, true_label, frame_cls, final_pred, baseline_pred):
        super().add_token(true_label, frame_cls, final_pred, baseline_pred)
        vote = utterance_vote([{"vowel": p} for p in final_pred])
        rec = self.utt_by_class[true_label]
        rec[0] += int(vote == true_label)
        rec[1] += 1

    def recall_by_class(self) -> dict:
        return {c: (correct / total if total else None) for c, (correct, total) in self.utt_by_class.items()}


# -- pair-error breakdown (a-eo, o-u, e-eu, eu-u, other) --------------------------------------------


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
    other = total_errors - sum(by_pair.values())
    return {
        "n_errors": total_errors,
        "by_pair_counts": {**by_pair, "other": other},
        "by_pair_share_of_all_errors": {
            k: (v / total_errors if total_errors else None)
            for k, v in {**by_pair, "other": other}.items()
        },
    }


def _variant_report(acc: RecallAccumulator, dt: float, extra: dict | None = None) -> dict:
    conf = acc.confusion_dict()
    pb = pair_breakdown_from_confusion(conf)
    ou_err = acc.ou_error_count()
    out = {
        **acc.summary(),
        "ou_error_count": ou_err,
        "ou_error_share_of_all_errors": (ou_err / pb["n_errors"] if pb["n_errors"] else None),
        "pair_error_breakdown": pb,
        "sil_recall": acc.recall_by_class().get(config.SILENCE_LABEL),
        "fold_seconds_total": dt,
    }
    if extra:
        out.update(extra)
    return out


# -- variant G: pooled 8-class MLP, no gender head ---------------------------------------------------


def run_variant_g(speaker_feats: dict, seed: int) -> tuple[RecallAccumulator, float]:
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    labels = dataset.vowel_set_labels(VOWEL_SET)
    acc = RecallAccumulator()
    t_start = time.time()

    for held_out_id, held_out in speaker_feats.items():
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        X_all, y_all = [], []
        for s in train_speakers:
            X, y = s.stacked(FEAT_KEY, VOWEL_SET, include_calibration=True, label_policy=LABEL_POLICY)
            if X.shape[0] == 0:
                continue
            X_all.append(X)
            y_all.append(y)
        Xtr, ytr = np.concatenate(X_all), np.concatenate(y_all)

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
            results = pretrained_frame_predictions(X_layer, head_obj, None)
            if not results:
                continue
            final_pred = np.array([r["vowel"] for r in results], dtype=object)
            frame_cls = held_out.frame_classes[idx]
            acc.add_token(tok.label, frame_cls, final_pred, None)

    return acc, time.time() - t_start


# -- variant H: per-gender 8-class MLP heads -----------------------------------------------------


def run_variant_h(speaker_feats: dict, seed: int) -> tuple[RecallAccumulator, float]:
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    labels = dataset.vowel_set_labels(VOWEL_SET)
    acc = RecallAccumulator()
    t_start = time.time()

    for held_out_id, held_out in speaker_feats.items():
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        by_gender: dict[str, list] = defaultdict(list)
        for s in train_speakers:
            by_gender[s.gender].append(s)

        heads = {}
        for gender, speakers in by_gender.items():
            X_g, y_g = [], []
            for s in speakers:
                X, y = s.stacked(FEAT_KEY, VOWEL_SET, include_calibration=True, label_policy=LABEL_POLICY)
                if X.shape[0] == 0:
                    continue
                X_g.append(X)
                y_g.append(y)
            if not X_g:
                continue
            Xg, yg = np.concatenate(X_g), np.concatenate(y_g)
            if len(set(yg.tolist())) < 2:
                continue
            scaler = StandardScaler().fit(Xg)
            params = dict(MLP_PARAMS)
            params["random_state"] = seed
            clf = MLPClassifier(**params)
            clf.fit(scaler.transform(Xg), yg)
            heads[gender] = _MLPHead(clf, scaler, [str(c) for c in clf.classes_])

        head_obj = heads.get(held_out.gender)
        if head_obj is None:
            raise RuntimeError(
                f"no trained head for gender={held_out.gender!r} at held_out={held_out_id} -- "
                f"should be unreachable (every gender has >=11 training speakers)."
            )

        for idx, (tok, feat_by_layer) in enumerate(held_out.tokens_feats):
            if tok.is_calibration or tok.label not in labels:
                continue
            X_layer = feat_by_layer[FEAT_KEY]
            results = pretrained_frame_predictions(X_layer, head_obj, None)
            if not results:
                continue
            final_pred = np.array([r["vowel"] for r in results], dtype=object)
            frame_cls = held_out.frame_classes[idx]
            acc.add_token(tok.label, frame_cls, final_pred, None)

    return acc, time.time() - t_start


VARIANT_RUNNERS = {"G_mlp_pooled": run_variant_g, "H_mlp_gender": run_variant_h}


# -- seed-plan decision (time budget) ------------------------------------------------------------


def decide_seed_plan(seed0_total_seconds: float, budget_s: float = TOTAL_TIME_BUDGET_S) -> dict:
    """Projects total time for the full G+H sweep at N seeds from the measured G+H seed-0 time,
    and picks the largest N in {3,2,1} that fits budget_s. Never reduces fold count -- all 32
    folds always run; only the number of seeds is adaptive."""
    if 3 * seed0_total_seconds <= budget_s:
        return {"n_seeds": 3, "seeds": [0, 1, 2], "reason": "3x seed-0 time fits ~2.5h budget"}
    if 2 * seed0_total_seconds <= budget_s:
        return {
            "n_seeds": 2, "seeds": [0, 1],
            "reason": f"3 seeds (~{3*seed0_total_seconds:.0f}s) would exceed ~2.5h budget; 2 fits",
        }
    return {
        "n_seeds": 1, "seeds": [0],
        "reason": (
            f"2 seeds (~{2*seed0_total_seconds:.0f}s) would exceed ~2.5h budget ({budget_s:.0f}s); "
            f"stopping at 1 seed. Seed-sensitivity comparison is INCOMPLETE."
        ),
    }


# -- CLI --------------------------------------------------------------------------------------------


def print_variant_line(key: str, seed: int, rep: dict, dt: float) -> None:
    print(
        f"[mlp_head] {key} seed={seed}: utt_acc={rep['utterance_accuracy']:.4f} "
        f"nuc_acc={rep['nucleus_only_frame_accuracy']:.4f} ou_errors={rep['ou_error_count']} "
        f"sil_recall={rep['sil_recall']} ({dt:.1f}s)"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cache_root = Path(args.cache_root)

    print(f"[mlp_head] loading cached L0 per_window features (condition={CONDITION_KEY}, "
          f"CPU-only, no GPU/encoder)...")
    t0 = time.time()
    speaker_feats = load_cached_speaker_features(args.data, cache_root=cache_root)
    print(f"[mlp_head] loaded {len(speaker_feats)} speakers in {time.time()-t0:.1f}s")

    variant_keys = list(VARIANT_RUNNERS.keys())
    per_seed_results: dict[str, dict[int, dict]] = {k: {} for k in variant_keys}
    timings = {}

    print("[mlp_head] running G/H seed 0 to measure cost before committing to more seeds...")
    t_seed0 = time.time()
    for key in variant_keys:
        print(f"[mlp_head] running {key} seed=0 (32-fold LOSO)...")
        acc, dt = VARIANT_RUNNERS[key](speaker_feats, seed=0)
        timings[f"{key}_seed0"] = dt
        rep = _variant_report(acc, dt, extra={"variant": key, "seed": 0})
        per_seed_results[key][0] = rep
        print_variant_line(key, 0, rep, dt)
    seed0_total_seconds = time.time() - t_seed0
    seed_plan = decide_seed_plan(seed0_total_seconds)
    seed_plan["seed0_total_seconds_measured"] = seed0_total_seconds
    print(f"[mlp_head] seed plan decision: {seed_plan}")

    for seed in seed_plan["seeds"][1:]:
        for key in variant_keys:
            print(f"[mlp_head] running {key} seed={seed} (32-fold LOSO)...")
            acc, dt = VARIANT_RUNNERS[key](speaker_feats, seed=seed)
            timings[f"{key}_seed{seed}"] = dt
            rep = _variant_report(acc, dt, extra={"variant": key, "seed": seed})
            per_seed_results[key][seed] = rep
            print_variant_line(key, seed, rep, dt)

    variants_report = {}
    for key in variant_keys:
        seeds_run = sorted(per_seed_results[key].keys())
        utt_accs = [per_seed_results[key][s]["utterance_accuracy"] for s in seeds_run]
        nuc_accs = [per_seed_results[key][s]["nucleus_only_frame_accuracy"] for s in seeds_run]
        ou_errs = [per_seed_results[key][s]["ou_error_count"] for s in seeds_run]
        variants_report[key] = {
            "per_seed": {str(s): per_seed_results[key][s] for s in seeds_run},
            "seeds_run": seeds_run,
            "utterance_accuracy_mean": float(np.mean(utt_accs)),
            "utterance_accuracy_range": float(max(utt_accs) - min(utt_accs)) if len(utt_accs) > 1 else 0.0,
            "nucleus_only_frame_accuracy_mean": float(np.mean(nuc_accs)),
            "nucleus_only_frame_accuracy_range": float(max(nuc_accs) - min(nuc_accs)) if len(nuc_accs) > 1 else 0.0,
            "ou_error_count_mean": float(np.mean(ou_errs)),
            "ou_error_count_range": float(max(ou_errs) - min(ou_errs)) if len(ou_errs) > 1 else 0.0,
        }

    g_rep = variants_report["G_mlp_pooled"]
    h_rep = variants_report["H_mlp_gender"]

    g_seed0 = per_seed_results["G_mlp_pooled"][0]
    control_reproduction_check = {
        "target": CONTROL_REFERENCE_SEED0,
        "actual_seed0": {
            "utterance_accuracy": g_seed0["utterance_accuracy"],
            "nucleus_only_frame_accuracy": g_seed0["nucleus_only_frame_accuracy"],
            "ou_error_count": g_seed0["ou_error_count"],
        },
        "utterance_accuracy_matches_within_0.01": abs(
            g_seed0["utterance_accuracy"] - CONTROL_REFERENCE_SEED0["utterance_accuracy"]
        ) < 0.01,
    }

    def vs_routed(rep: dict) -> dict:
        return {
            "utterance_accuracy_mean_delta": rep["utterance_accuracy_mean"]
            - ROUTED_ARCHITECTURE_REFERENCE["utterance_accuracy_mean"],
            "nucleus_frame_accuracy_mean_delta": rep["nucleus_only_frame_accuracy_mean"]
            - ROUTED_ARCHITECTURE_REFERENCE["nucleus_only_frame_accuracy_mean"],
            "ou_error_count_mean_delta": rep["ou_error_count_mean"]
            - ROUTED_ARCHITECTURE_REFERENCE["ou_error_count_mean"],
            "beats_routed_on_utterance_accuracy": rep["utterance_accuracy_mean"]
            > ROUTED_ARCHITECTURE_REFERENCE["utterance_accuracy_mean"],
            "beats_routed_on_nucleus_frame_accuracy": rep["nucleus_only_frame_accuracy_mean"]
            > ROUTED_ARCHITECTURE_REFERENCE["nucleus_only_frame_accuracy_mean"],
            "beats_routed_on_ou_error_count": rep["ou_error_count_mean"]
            < ROUTED_ARCHITECTURE_REFERENCE["ou_error_count_mean"],
        }

    comparison_vs_routed_architecture = {
        "routed_architecture_reference": ROUTED_ARCHITECTURE_REFERENCE,
        "G_mlp_pooled_vs_routed": vs_routed(g_rep),
        "H_mlp_gender_vs_routed": vs_routed(h_rep),
    }

    # best variant = higher nucleus-frame-accuracy mean (the headline metric for this residual-error
    # question); ties broken by utterance accuracy mean.
    best_key = max(
        variant_keys,
        key=lambda k: (variants_report[k]["nucleus_only_frame_accuracy_mean"],
                       variants_report[k]["utterance_accuracy_mean"]),
    )
    best_seed0_rep = per_seed_results[best_key][0]
    best_variant_report = {
        "best_variant": best_key,
        "sil_recall_per_seed": {
            str(s): per_seed_results[best_key][s]["sil_recall"] for s in sorted(per_seed_results[best_key])
        },
        "pair_error_breakdown_seed0": best_seed0_rep["pair_error_breakdown"],
    }

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "condition": {
            "model": "kresnik/wav2vec2-large-xlsr-korean", "layer": 12,
            "window": "L=0 causal 800ms, per_window norm (L0_normi, deployable)",
            "vowel_set": VOWEL_SET, "label_policy": LABEL_POLICY,
        },
        "mlp_params": MLP_PARAMS,
        "n_speakers": len(speaker_feats),
        "seed_plan": seed_plan,
        "variants": variants_report,
        "control_reproduction_check_G_seed0_vs_speaker_ref_E_mlp_frame": control_reproduction_check,
        "comparison_vs_routed_architecture": comparison_vs_routed_architecture,
        "best_variant_report": best_variant_report,
        "timings_s": timings,
    }

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else out_dir / f"mlp_head_{ts}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[mlp_head] saved {out}")


if __name__ == "__main__":
    main()
