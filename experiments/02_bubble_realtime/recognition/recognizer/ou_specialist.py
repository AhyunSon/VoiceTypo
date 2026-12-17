"""python -m recognizer.ou_specialist --data ../voice_collector/data

FOCUSED EXPERIMENT, NOT PRODUCTION CODE.

Question: does a dedicated o-vs-u specialist reduce the dominant residual error of the project's
current best DEPLOYABLE configuration -- frozen wav2vec2-large-xlsr-korean layer 12, strictly
causal 800ms window, per_window normalization (streaming_pretrained.py's L=0 "L0_normi"
condition), per-fold gender-head LDA, label_policy="nucleus", vowel_set="v7"?  That config scores
0.8676 utterance accuracy / 82.45% nucleus-frame accuracy (n=233108), and o<->u alone accounts for
10,520 of 40,917 remaining errors (25.7%) -- by far the largest single confusable pair, with the
smallest improvement (-6%) from the MFCC->pretrained-features transition of any tracked pair.

THE CONTROL (why a plain linear 2-class model is not expected to win):
Under a shared-covariance assumption, LDA's discriminant direction between two classes is
proportional to inv(Sigma) @ (mu_o - mu_u). The 8-class LDA's own o-vs-u boundary already has
exactly that form; a 2-class LDA specialist only changes whether Sigma is pooled over 8 classes
or just 2. So a *linear* specialist should move the needle little if at all. Any real gain must
come from relaxing the shared-covariance assumption -- i.e. a genuinely nonlinear boundary. Hence:
  (a) 2-class LDA                          -- CONTROL, expected ~no change
  (b) QDA (per-class covariance)           -- candidate, nonlinear
  (c) small MLP (one 64-unit hidden layer) -- candidate, nonlinear
  (d) logistic regression (L2)             -- second linear reference
Interpretation: linear~unchanged AND nonlinear improves -> shared-covariance was the limiter.
Both fail -> o/u is irreducible in this feature representation (itself a finding).

ROUTING (two variants, both reported for every specialist):
  ruleA "top1":          replace the main model's per-frame decision with the specialist's
                          whenever the main model's (causally-smoothed) top-1 prediction is o or u.
  ruleB "top1top2_set":  stricter subset of ruleA -- replace only when {top1, top2} == {"o","u"}
                          EXACTLY (both members of the main model's own top-2 shortlist are o/u).
Since specialists are binary o/u classifiers, every replaced frame's predicted class is always
o or u both before and after routing -- so by construction only the "pred==o" / "pred==u" columns
of the nucleus-frame confusion matrix can change. This is checked empirically, not just assumed.

LOSO DISCIPLINE: exactly 32 folds (never leave-one-TAKE-out). Per fold, the main 8-class model AND
every specialist are fit using ONLY the 31 non-held-out speakers. QDA's reg_param is selected by a
further inner split *within* those 31 training speakers (never touching the held-out speaker) --
see select_qda_reg_param.

Reuses unmodified from recognizer.pretrained / recognizer.streaming_pretrained: PretrainedSpeakerFeatures,
pretrained_frame_predictions, FEAT_KEY/_cache_path/LAYER constants. model.py / VowelModel / pretrained.py /
streaming_pretrained.py are not modified. All 704 recordings' L0 per_window features are already cached
on disk (.cache/pretrained_windowed/.../L0_normi) from a prior streaming_pretrained.py run, so this module
never touches the encoder or the GPU -- pure CPU/sklearn, safe to run alongside a concurrent GPU job.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, dataset, gating, nucleus
from .model import VowelModel
from .pipeline import load_wav_mono
from .pretrained import PretrainedSpeakerFeatures, _model_slug, pretrained_frame_predictions
from .streaming import calibration_ref_rms, utterance_vote
from .streaming_pretrained import FEAT_KEY, LAYER, _cache_path

MODEL_NAME = "kresnik/wav2vec2-large-xlsr-korean"
VOWEL_SET = "v7"
HEAD = "gender"
LABEL_POLICY = "nucleus"
CONDITION_KEY = "L0_normi"  # L=0, per_window normalization: the deployable winner
CACHE_ROOT = Path(".cache/pretrained_windowed")

OU_CLASSES = ("o", "u")
SPECIALIST_NAMES = ("lda", "qda", "mlp", "logreg")
ROUTING_RULES = ("ruleA_top1", "ruleB_top1top2set")

QDA_REG_GRID = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
N_INNER_VAL_SPEAKERS = 5  # held back from the 31 training speakers, for QDA reg_param selection only
INNER_SPLIT_SEED = 0

MLP_PARAMS = dict(
    hidden_layer_sizes=(64,),
    activation="relu",
    alpha=1e-3,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=10,
    max_iter=300,
    random_state=0,
)
LOGREG_PARAMS = dict(penalty="l2", C=1.0, solver="lbfgs", max_iter=2000)

REFERENCE = {
    "utterance_accuracy": 0.8676,
    "nucleus_only_frame_accuracy": 0.8245,
    "ou_error_count": 10520,
    "ou_error_share_of_all_errors": 0.2571,
    "n_nucleus_frames": 233108,
}

CONFUSABLE_PAIRS = gating.CONFUSABLE_PAIRS  # {o,u} {a,eo} {eu,u} {e,eu} -- for the "other pairs" check


# -- loading cached features (no encoder / no GPU -- cache is already complete) --------------------


def load_cached_speaker_features(
    data_dir, cache_root: Path = CACHE_ROOT, model_slug: str | None = None, condition_key: str = CONDITION_KEY
) -> dict[str, PretrainedSpeakerFeatures]:
    model_slug = model_slug or _model_slug(MODEL_NAME)
    tokens = dataset.load_dataset(data_dir)
    groups = dataset.group_by_speaker(tokens)

    out = {}
    for spk_id, toks in groups.items():
        calib = dataset.calibration_token(toks)
        if calib is None:
            raise ValueError(f"speaker {spk_id} has no calibration recording")
        ref_rms = calibration_ref_rms(load_wav_mono(calib.wav_path), config.SAMPLE_RATE)

        tokens_feats = []
        frame_classes = []
        for t in toks:
            path = _cache_path(cache_root, model_slug, condition_key, t.speaker_id, t.wav_path.stem)
            if not path.exists():
                raise FileNotFoundError(
                    f"missing cached feature for {t.speaker_id}/{t.wav_path.name} at {path} -- "
                    f"this module only reuses the existing streaming_pretrained.py cache and "
                    f"refuses to run the encoder (keeps this experiment CPU-only)."
                )
            with np.load(path) as npz:
                feat = npz["feat"].astype(np.float32)
            tokens_feats.append((t, {FEAT_KEY: feat}))
            wav = load_wav_mono(t.wav_path)
            frame_classes.append(nucleus.classify_frames(wav))

        out[spk_id] = PretrainedSpeakerFeatures(
            speaker_id=spk_id, gender=toks[0].gender, ref_rms=ref_rms,
            tokens_feats=tokens_feats, frame_classes=frame_classes,
        )
    return out


# -- per-fold training data ------------------------------------------------------------------------


def collect_fold_training_data(train_speakers, held_out_gender: str):
    """One pass over the 31 training speakers' stacked (label_policy=nucleus) features, used for
    BOTH the main 8-class model and the o/u specialists (so stacked() is never called twice)."""
    X_all, y_all = [], []
    X_gender, y_gender = [], []
    ou_by_speaker = []  # list of (speaker_id, X_ou, y_ou) -- o/u-only nucleus frames

    for s in train_speakers:
        X, y = s.stacked(FEAT_KEY, VOWEL_SET, include_calibration=True, label_policy=LABEL_POLICY)
        if X.shape[0] == 0:
            continue
        X_all.append(X)
        y_all.append(y)
        if s.gender == held_out_gender:
            X_gender.append(X)
            y_gender.append(y)
        mask = np.isin(y, OU_CLASSES)
        if np.any(mask):
            ou_by_speaker.append((s.speaker_id, X[mask], y[mask]))

    return X_all, y_all, X_gender, y_gender, ou_by_speaker


def fit_main_model(X_all, y_all, X_gender, y_gender, held_out_gender: str) -> VowelModel:
    model_obj = VowelModel(vowel_set=VOWEL_SET, feature_dim=X_all[0].shape[1])
    model_obj.fit_head("all", np.concatenate(X_all), np.concatenate(y_all))
    if X_gender and len(set(np.concatenate(y_gender).tolist())) >= 2:
        model_obj.fit_head(held_out_gender, np.concatenate(X_gender), np.concatenate(y_gender))
    return model_obj


# -- o/u specialists --------------------------------------------------------------------------------


class _Specialist:
    """Thin predict()-only wrapper so MLP/logreg's StandardScaler step is transparent to callers;
    LDA/QDA get scaler=None (raw features, consistent with how the main 8-class model uses them)."""

    def __init__(self, clf, scaler=None):
        self.clf = clf
        self.scaler = scaler

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.clf.predict(X)


def select_qda_reg_param(
    ou_by_speaker, grid=QDA_REG_GRID, n_inner_val=N_INNER_VAL_SPEAKERS, seed=INNER_SPLIT_SEED
) -> tuple[float, dict]:
    """Picks QDA's reg_param via an inner split OF THE 31 TRAINING SPEAKERS ONLY (never the
    held-out test speaker): n_inner_val of them held back as inner-validation, the grid fit on
    the rest. Deterministic given `seed` (reshuffled identically every fold, which is fine since
    the 31-speaker POOL differs fold to fold even with a fixed seed)."""
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    ids = sorted(sid for sid, _, _ in ou_by_speaker)
    rng = np.random.RandomState(seed)
    order = list(ids)
    rng.shuffle(order)
    n_val = max(1, min(n_inner_val, len(order) // 4))
    inner_val_ids = set(order[:n_val])

    tr_X, tr_y, val_X, val_y = [], [], [], []
    for sid, X, y in ou_by_speaker:
        (val_X if sid in inner_val_ids else tr_X).append(X)
        (val_y if sid in inner_val_ids else tr_y).append(y)

    if not tr_X or not val_X:
        fallback = grid[len(grid) // 2]
        return fallback, {"note": "degenerate inner split, used grid midpoint", "fallback": fallback}

    Xtr, ytr = np.concatenate(tr_X), np.concatenate(tr_y)
    Xval, yval = np.concatenate(val_X), np.concatenate(val_y)

    scores = {}
    for reg in grid:
        clf = QuadraticDiscriminantAnalysis(reg_param=reg)
        clf.fit(Xtr, ytr)
        scores[reg] = float(clf.score(Xval, yval))
    best = max(scores, key=scores.get)
    return best, scores


def fit_specialists(ou_by_speaker) -> tuple[dict[str, _Specialist], dict]:
    """Fits all 4 specialists on the pooled o/u nucleus frames of the 31 training speakers.
    Returns (specialists, diagnostics) where diagnostics carries the QDA reg_param search."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    X_ou = np.concatenate([x for _, x, _ in ou_by_speaker])
    y_ou = np.concatenate([y for _, _, y in ou_by_speaker])

    specialists = {}

    lda = LinearDiscriminantAnalysis(solver="svd")
    lda.fit(X_ou, y_ou)
    specialists["lda"] = _Specialist(lda)

    best_reg, qda_scores = select_qda_reg_param(ou_by_speaker)
    qda = QuadraticDiscriminantAnalysis(reg_param=best_reg)
    qda.fit(X_ou, y_ou)
    specialists["qda"] = _Specialist(qda)

    scaler_mlp = StandardScaler().fit(X_ou)
    mlp = MLPClassifier(**MLP_PARAMS)
    mlp.fit(scaler_mlp.transform(X_ou), y_ou)
    specialists["mlp"] = _Specialist(mlp, scaler=scaler_mlp)

    scaler_lr = StandardScaler().fit(X_ou)
    logreg = LogisticRegression(**LOGREG_PARAMS)
    logreg.fit(scaler_lr.transform(X_ou), y_ou)
    specialists["logreg"] = _Specialist(logreg, scaler=scaler_lr)

    diagnostics = {
        "qda_reg_param_chosen": best_reg,
        "qda_inner_val_scores": qda_scores,
        "n_ou_train_frames": int(X_ou.shape[0]),
        "n_ou_train_frames_by_class": {c: int(np.sum(y_ou == c)) for c in OU_CLASSES},
    }
    return specialists, diagnostics


# -- per-token frame-level evaluation + routing ------------------------------------------------------


class Accumulator:
    """Running totals for one (specialist, rule) condition, or the baseline (no specialist)."""

    def __init__(self):
        self.nuc_correct = 0
        self.nuc_total = 0
        self.utt_correct = 0
        self.utt_total = 0
        self.confusion = defaultdict(Counter)  # true -> Counter(pred -> count), nucleus frames only
        # true/baseline_pred/new_pred transition counts where this variant's nucleus-frame
        # prediction differs from the baseline's (populated only for non-baseline accumulators).
        self.transitions = Counter()

    def add_token(self, true_label: str, frame_cls: np.ndarray, final_pred: np.ndarray, baseline_pred: np.ndarray | None):
        vote = utterance_vote([{"vowel": p} for p in final_pred])
        self.utt_correct += int(vote == true_label)
        self.utt_total += 1

        nuc_mask = frame_cls == "nucleus"
        if np.any(nuc_mask):
            preds = final_pred[nuc_mask]
            self.nuc_total += int(nuc_mask.sum())
            self.nuc_correct += int(np.sum(preds == true_label))
            for p in preds:
                self.confusion[true_label][p] += 1
            if baseline_pred is not None:
                base_preds = baseline_pred[nuc_mask]
                changed = preds != base_preds
                if np.any(changed):
                    for bp, np_ in zip(base_preds[changed], preds[changed]):
                        self.transitions[(true_label, bp, np_)] += 1

    def summary(self) -> dict:
        return {
            "utterance_accuracy": self.utt_correct / self.utt_total if self.utt_total else None,
            "nucleus_only_frame_accuracy": self.nuc_correct / self.nuc_total if self.nuc_total else None,
            "n_utterances": self.utt_total,
            "n_nucleus_frames": self.nuc_total,
        }

    def confusion_dict(self) -> dict:
        return {t: dict(c) for t, c in self.confusion.items()}

    def ou_error_count(self) -> int:
        c = self.confusion
        return int(c.get("o", Counter()).get("u", 0) + c.get("u", Counter()).get("o", 0))

    def total_nucleus_errors(self) -> int:
        total = 0
        for t, preds in self.confusion.items():
            for p, n in preds.items():
                if p != t:
                    total += n
        return total

    def transitions_dict(self) -> dict:
        return {f"{t}:{bp}->{np_}": n for (t, bp, np_), n in self.transitions.most_common()}


def evaluate_fold(
    held_out: PretrainedSpeakerFeatures,
    model_obj: VowelModel,
    specialists: dict[str, _Specialist],
    labels: list[str],
    accs: dict[str, Accumulator],
    routed_stats: dict[str, dict],
):
    """Scores one held-out speaker's non-calibration tokens, updating `accs` (keyed
    "baseline" and "<specialist>__<rule>") and `routed_stats` (keyed by rule, shared across
    specialists since the routing MASK depends only on the main model, not on which specialist
    answers it) in place."""
    for idx, (tok, feat_by_layer) in enumerate(held_out.tokens_feats):
        if tok.is_calibration or tok.label not in labels:
            continue
        X_layer = feat_by_layer[FEAT_KEY]
        results = pretrained_frame_predictions(X_layer, model_obj, held_out.gender)
        if not results:
            continue

        main_pred = np.array([r["vowel"] for r in results], dtype=object)
        main_top2 = np.array([r["runner_up"] for r in results], dtype=object)
        frame_cls = held_out.frame_classes[idx]
        if len(frame_cls) != len(main_pred):
            raise RuntimeError(
                f"frame_classes/results length mismatch for {held_out.speaker_id}/{tok.wav_path}: "
                f"{len(frame_cls)} vs {len(main_pred)}"
            )

        route_A = np.isin(main_pred, OU_CLASSES)
        route_B = route_A & np.isin(main_top2, OU_CLASSES)  # top1 in {o,u} AND top2 is the other one

        true_label = tok.label
        accs["baseline"].add_token(true_label, frame_cls, main_pred, None)

        for rule, route_mask in (("ruleA_top1", route_A), ("ruleB_top1top2set", route_B)):
            rs = routed_stats[rule]
            rs["n_routed"] += int(route_mask.sum())
            if np.any(route_mask):
                rs["baseline_correct"] += int(np.sum(main_pred[route_mask] == true_label))
                rs["n_routed_nucleus"] += int(np.sum(route_mask & (frame_cls == "nucleus")))

        if np.any(route_A):
            X_routed = X_layer[route_A]
            for name, spec in specialists.items():
                spec_pred_on_A = spec.predict(X_routed)
                spec_full = main_pred.copy()
                spec_full[route_A] = spec_pred_on_A  # = final_pred for ruleA

                final_A = spec_full
                final_B = main_pred.copy()
                final_B[route_B] = spec_full[route_B]  # route_B subset of route_A

                accs[f"{name}__ruleA_top1"].add_token(true_label, frame_cls, final_A, main_pred)
                accs[f"{name}__ruleB_top1top2set"].add_token(true_label, frame_cls, final_B, main_pred)

                routed_stats["ruleA_top1"]["specialist_correct"][name] += int(
                    np.sum(spec_pred_on_A == true_label)
                )
                if np.any(route_B):
                    routed_stats["ruleB_top1top2set"]["specialist_correct"][name] += int(
                        np.sum(spec_full[route_B] == true_label)
                    )
        else:
            for name in specialists:
                accs[f"{name}__ruleA_top1"].add_token(true_label, frame_cls, main_pred, main_pred)
                accs[f"{name}__ruleB_top1top2set"].add_token(true_label, frame_cls, main_pred, main_pred)


# -- top-level LOSO sweep ------------------------------------------------------------------------


def run_experiment(speaker_feats: dict[str, PretrainedSpeakerFeatures], specialist_names=SPECIALIST_NAMES) -> dict:
    labels = dataset.vowel_set_labels(VOWEL_SET)

    accs: dict[str, Accumulator] = {"baseline": Accumulator()}
    for name in specialist_names:
        for rule in ROUTING_RULES:
            accs[f"{name}__{rule}"] = Accumulator()

    routed_stats = {
        rule: {"n_routed": 0, "n_routed_nucleus": 0, "baseline_correct": 0,
               "specialist_correct": {name: 0 for name in specialist_names}}
        for rule in ROUTING_RULES
    }

    fold_diagnostics = []
    other_pair_changed_flags = []

    t_start = time.time()
    for fold_i, (held_out_id, held_out) in enumerate(speaker_feats.items(), start=1):
        t0 = time.time()
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        X_all, y_all, X_gender, y_gender, ou_by_speaker = collect_fold_training_data(
            train_speakers, held_out.gender
        )
        model_obj = fit_main_model(X_all, y_all, X_gender, y_gender, held_out.gender)
        specialists, diag = fit_specialists(ou_by_speaker)
        specialists = {k: v for k, v in specialists.items() if k in specialist_names}

        evaluate_fold(held_out, model_obj, specialists, labels, accs, routed_stats)

        dt = time.time() - t0
        diag["held_out_speaker"] = held_out_id
        diag["fold_seconds"] = dt
        fold_diagnostics.append(diag)
        print(
            f"[ou_specialist] fold {fold_i}/{len(speaker_feats)} held_out={held_out_id} "
            f"qda_reg={diag['qda_reg_param_chosen']} ({dt:.1f}s, elapsed {time.time()-t_start:.0f}s)"
        )

    total_s = time.time() - t_start

    # -- "did any other pair get worse?" check --------------------------------------------------
    baseline_conf = accs["baseline"].confusion_dict()
    other_pair_report = {}
    for name in specialist_names:
        for rule in ROUTING_RULES:
            key = f"{name}__{rule}"
            variant_conf = accs[key].confusion_dict()
            changed_cells = []
            for true_c in set(baseline_conf) | set(variant_conf):
                base_row = baseline_conf.get(true_c, {})
                var_row = variant_conf.get(true_c, {})
                for pred_c in set(base_row) | set(var_row):
                    b, v = base_row.get(pred_c, 0), var_row.get(pred_c, 0)
                    if b != v:
                        changed_cells.append({"true": true_c, "pred": pred_c, "baseline": b, "variant": v})
            # invariant: every changed cell's pred must be "o" or "u" (specialists are binary o/u
            # classifiers, and routing only ever overwrites frames whose BASELINE pred was o/u --
            # so no column other than pred=="o"/"u" can move).
            bad = [c for c in changed_cells if c["pred"] not in OU_CLASSES]
            other_pair_report[key] = {
                "changed_confusion_cells": sorted(changed_cells, key=lambda c: -abs(c["variant"] - c["baseline"])),
                "cells_changed_outside_pred_o_u": bad,
                "invariant_held": len(bad) == 0,
                "transitions": accs[key].transitions_dict(),
            }
            other_pair_changed_flags.append((key, len(bad) == 0))

    # -- pair-aware error breakdown per variant (reuses gating's pair-share convention) ----------
    def pair_breakdown_from_confusion(conf: dict) -> dict:
        by_pair = {}
        total_errors = 0
        for t, preds in conf.items():
            for p, n in preds.items():
                if p != t:
                    total_errors += n
        for pair in sorted(CONFUSABLE_PAIRS, key=lambda s: sorted(s)):
            a, b = sorted(pair)
            cnt = conf.get(a, {}).get(b, 0) + conf.get(b, {}).get(a, 0)
            by_pair[f"{a}-{b}"] = cnt
        return {
            "n_errors": total_errors,
            "by_pair_counts": by_pair,
            "by_pair_share_of_all_errors": {k: (v / total_errors if total_errors else None) for k, v in by_pair.items()},
        }

    variant_reports = {}
    baseline_summary = accs["baseline"].summary()
    baseline_pair = pair_breakdown_from_confusion(baseline_conf)
    variant_reports["baseline"] = {
        **baseline_summary,
        "pair_error_breakdown": baseline_pair,
        "ou_error_count": accs["baseline"].ou_error_count(),
        "ou_error_share_of_all_errors": (
            accs["baseline"].ou_error_count() / baseline_pair["n_errors"] if baseline_pair["n_errors"] else None
        ),
    }

    for name in specialist_names:
        for rule in ROUTING_RULES:
            key = f"{name}__{rule}"
            acc = accs[key]
            conf = acc.confusion_dict()
            pb = pair_breakdown_from_confusion(conf)
            ou_err = acc.ou_error_count()
            variant_reports[key] = {
                **acc.summary(),
                "pair_error_breakdown": pb,
                "ou_error_count": ou_err,
                "ou_error_share_of_all_errors": ou_err / pb["n_errors"] if pb["n_errors"] else None,
                "other_pair_check": other_pair_report[key],
            }

    # -- specialist-in-isolation accuracy on routed frames (utterance-vote-eligible frames, i.e.
    #    ALL evaluated frames whose routing condition fired -- not restricted to nucleus) --------
    routed_summary = {}
    for rule in ROUTING_RULES:
        rs = routed_stats[rule]
        n_routed = rs["n_routed"]
        routed_summary[rule] = {
            "n_routed_frames_all": n_routed,
            "n_routed_frames_nucleus": rs["n_routed_nucleus"],
            "baseline_accuracy_on_routed_frames": (rs["baseline_correct"] / n_routed if n_routed else None),
            "specialist_accuracy_on_routed_frames": {
                name: (rs["specialist_correct"][name] / n_routed if n_routed else None)
                for name in specialist_names
            },
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "condition": {
            "model": MODEL_NAME, "layer": LAYER, "window": "L=0 causal 800ms, per_window norm (L0_normi)",
            "vowel_set": VOWEL_SET, "head": HEAD, "label_policy": LABEL_POLICY,
        },
        "reference_deployable_config": REFERENCE,
        "n_speakers": len(speaker_feats),
        "specialists_run": list(specialist_names),
        "specialist_settings": {
            "lda": {"solver": "svd"},
            "qda": {"reg_param_grid": QDA_REG_GRID, "selection": "inner split of training-fold speakers only, see per-fold diagnostics"},
            "mlp": MLP_PARAMS,
            "logreg": LOGREG_PARAMS,
        },
        "variants": variant_reports,
        "routed_frame_isolation_accuracy": routed_summary,
        "per_fold_diagnostics": fold_diagnostics,
        "other_pair_invariant_held_for_all_variants": all(ok for _, ok in other_pair_changed_flags),
        "timings_s": {"total": total_s, "mean_per_fold": total_s / len(speaker_feats)},
    }
    return report


# -- CLI --------------------------------------------------------------------------------------------


def print_summary(report: dict) -> None:
    print("\n=== ou_specialist report ===")
    b = report["variants"]["baseline"]
    print(
        f"baseline: utt_acc={b['utterance_accuracy']:.4f} nuc_acc={b['nucleus_only_frame_accuracy']:.4f} "
        f"ou_errors={b['ou_error_count']} (share={b['ou_error_share_of_all_errors']:.4f})"
    )
    for name in report["specialists_run"]:
        for rule in ROUTING_RULES:
            v = report["variants"][f"{name}__{rule}"]
            print(
                f"{name:8} {rule:20} utt_acc={v['utterance_accuracy']:.4f} "
                f"nuc_acc={v['nucleus_only_frame_accuracy']:.4f} ou_errors={v['ou_error_count']:6d} "
                f"share={v['ou_error_share_of_all_errors']:.4f} "
                f"invariant_held={v['other_pair_check']['invariant_held']}"
            )
    print(f"other_pair_invariant_held_for_all_variants={report['other_pair_invariant_held_for_all_variants']}")
    print(f"total time: {report['timings_s']['total']:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    ap.add_argument("--specialists", default=",".join(SPECIALIST_NAMES),
                     help="comma-separated subset of lda,qda,mlp,logreg (for trimming the sweep "
                          "if it runs long; never reduces fold count)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cache_root = Path(args.cache_root)
    specialist_names = tuple(args.specialists.split(","))

    print(f"[ou_specialist] loading cached L0 per_window features for all speakers "
          f"(condition={CONDITION_KEY}, no GPU/encoder use)...")
    t0 = time.time()
    speaker_feats = load_cached_speaker_features(args.data, cache_root=cache_root)
    print(f"[ou_specialist] loaded {len(speaker_feats)} speakers in {time.time()-t0:.1f}s")

    report = run_experiment(speaker_feats, specialist_names=specialist_names)
    print_summary(report)

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else out_dir / f"ou_specialist_{ts}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ou_specialist] saved {out}")


if __name__ == "__main__":
    main()
