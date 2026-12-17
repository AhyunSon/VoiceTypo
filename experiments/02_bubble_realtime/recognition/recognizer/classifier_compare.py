"""python -m recognizer.classifier_compare --data ../voice_collector/data --features mfcc --classifier lda

PAPER EXPERIMENT, NOT PRODUCTION CODE. CPU-only (numpy/sklearn); never imports torch.

Question: was the feature representation the bottleneck, not the classifier? Prior evidence
(log-mel CNN matching LDA, 17->31 training speakers changing nothing, only pretrained features
helping, +8pp) is suggestive but not a controlled grid. This module runs the direct 3-classifier
x 2-feature-set grid under one IDENTICAL protocol, varying only {classifier, feature set}:

               MFCC (13-dim)        pretrained wav2vec2 (1024-dim)
  LinearSVC    --features mfcc      --features pretrained  --classifier svm
  LDA          --classifier lda
  MLP                               --classifier mlp (seeds 0,1,2)

Fixed protocol, every cell:
  - 32-fold LOSO (train on 31 speakers, test on the held-out one). Never leave-one-take-out.
  - vowel_set="v7" (7 vowels + silence), label_policy="nucleus" (TRAINING LABELS ONLY -- see
    pipeline.SpeakerFeatures.stacked / pretrained.PretrainedSpeakerFeatures.stacked docstrings).
  - Pooled, no per-gender heads (measured: gender heads are +0.45pp noise for LDA, -1.19pp
    actively harmful for MLP -- recognizer/mlp_head.py).
  - All 704 recordings, including the 23 qcPassed=false ones -- dataset.load_dataset never
    filters on qcPassed, so this is already the default; nothing to special-case.
  - Evaluation, same for every cell regardless of classifier (so LinearSVC's lack of calibrated
    probabilities is not a problem): per-frame prediction is a plain argmax class label
    (clf.predict(X), no causal STABLE_FRAMES smoothing -- that smoothing is an exhibition-latency
    device, not part of this classifier-comparison protocol). utterance_accuracy is a majority
    vote (streaming.utterance_vote) over EVERY frame of the held-out recording (all-frames
    denominator, matching evaluate.py/pretrained.py's frame_total convention). Separately,
    nucleus_only_frame_accuracy restricts the frame-level denominator to nucleus.classify_frames
    frames only (the operative, paper-reported frame metric) -- both denominators are reported
    explicitly in every output JSON.

Feature sets:
  - mfcc: recognizer.pipeline.build_all_speaker_features -- the existing MFCC c1-c12 +
    calibration-relative-energy (13-dim) path. Nothing new here; reused unmodified.
  - pretrained: recognizer.ou_specialist.load_cached_speaker_features, which reads the EXISTING
    streaming_pretrained.py L=0/per_window ("L0_normi") disk cache
    (.cache/pretrained_windowed/kresnik__wav2vec2-large-xlsr-korean/L0_normi/...). Never
    re-extracts -- raises FileNotFoundError if a cached recording is missing, by design (keeps
    this module CPU-only, no encoder, no GPU).

Classifiers (recognizer/model.py and recognizer/mlp_head.py's settings, reused verbatim):
  - lda: sklearn LinearDiscriminantAnalysis(solver="svd"). Deterministic, no scaling (matches
    model.py -- LDA's own whitening makes external scaling a no-op on its decision boundary).
  - svm: sklearn LinearSVC (linear kernel only -- RBF is infeasible at ~230k frames x 32 folds).
    StandardScaler fit on TRAIN ONLY, per fold (LinearSVC is scale-sensitive; LDA isn't). Fixed
    random_state, max_iter=20000. Convergence is checked via clf.n_iter_ reaching max_iter AND via
    catching sklearn.exceptions.ConvergenceWarning during fit -- both are recorded per fold in the
    report's "convergence" block; a cell whose folds all converged reports that explicitly rather
    than silently printing a number.
  - mlp: sklearn MLPClassifier, hidden_layer_sizes=(64,), relu, alpha=1e-3, early_stopping=True,
    validation_fraction=0.15, n_iter_no_change=10, max_iter=300, StandardScaler fit on TRAIN ONLY
    per fold. --seed selects random_state (run 0, 1, 2 as separate invocations -- single-seed MLP
    results are not reportable on this project, measured spread up to 0.60pp).

Reuses unmodified: pipeline.build_all_speaker_features, ou_specialist.load_cached_speaker_features
(+ its CACHE_ROOT), streaming_pretrained.FEAT_KEY, streaming.utterance_vote, dataset, nucleus,
config. No existing module is modified by this file.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import dataset
from .ou_specialist import CACHE_ROOT as PRETRAINED_CACHE_ROOT
from .ou_specialist import load_cached_speaker_features
from .pipeline import build_all_speaker_features
from .streaming import utterance_vote
from .streaming_pretrained import FEAT_KEY

VOWEL_SET = "v7"
DEFAULT_LABEL_POLICY = "nucleus"  # training labels only; evaluation protocol is unaffected (see module docstring)

MLP_PARAMS = dict(
    hidden_layer_sizes=(64,),
    activation="relu",
    alpha=1e-3,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=10,
    max_iter=300,
)
SVM_MAX_ITER = 20000
SVM_RANDOM_STATE = 0

FEATURE_KINDS = ("mfcc", "pretrained")
CLASSIFIER_KINDS = ("lda", "svm", "mlp")


# -- feature loading ---------------------------------------------------------------------------------


def load_features(features_kind: str, data_dir, cache_root: Path):
    if features_kind == "mfcc":
        return build_all_speaker_features(data_dir)
    if features_kind == "pretrained":
        return load_cached_speaker_features(data_dir, cache_root=cache_root)
    raise ValueError(f"unknown features_kind: {features_kind!r}")


def stacked_for(speaker_feats_obj, features_kind: str, label_policy: str):
    """Pooled (no gender split) stacked (X, y) training pairs for one speaker."""
    if features_kind == "mfcc":
        return speaker_feats_obj.stacked(VOWEL_SET, include_calibration=True, label_policy=label_policy)
    return speaker_feats_obj.stacked(FEAT_KEY, VOWEL_SET, include_calibration=True, label_policy=label_policy)


def test_frames_for(feat, features_kind: str) -> np.ndarray:
    """feat is held_out.tokens_feats[i][1]: a plain (T,13) array for mfcc, or a {layer:(T,1024)}
    dict for pretrained -- mirrors pretrained.PretrainedSpeakerFeatures's own tokens_feats shape."""
    if features_kind == "mfcc":
        return feat
    return feat[FEAT_KEY]


# -- classifier fitting / prediction ------------------------------------------------------------------


def fit_classifier(classifier_kind: str, Xtr: np.ndarray, ytr: np.ndarray, seed: int):
    """Returns (clf, scaler_or_None, convergence_info_dict_or_None)."""
    if classifier_kind == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        clf = LinearDiscriminantAnalysis(solver="svd")
        clf.fit(Xtr, ytr)
        return clf, None, None

    if classifier_kind == "svm":
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC

        scaler = StandardScaler().fit(Xtr)
        clf = LinearSVC(random_state=SVM_RANDOM_STATE, max_iter=SVM_MAX_ITER)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(scaler.transform(Xtr), ytr)
            hit_warning = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        n_iter = clf.n_iter_
        n_iter_max = int(np.max(n_iter)) if np.ndim(n_iter) else int(n_iter)
        converged = (not hit_warning) and n_iter_max < SVM_MAX_ITER
        conv_info = {
            "converged": bool(converged),
            "hit_convergence_warning": bool(hit_warning),
            "n_iter_max": n_iter_max,
            "max_iter": SVM_MAX_ITER,
        }
        return clf, scaler, conv_info

    if classifier_kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(Xtr)
        params = dict(MLP_PARAMS)
        params["random_state"] = seed
        clf = MLPClassifier(**params)
        clf.fit(scaler.transform(Xtr), ytr)
        return clf, scaler, None

    raise ValueError(f"unknown classifier_kind: {classifier_kind!r}")


def predict_frames(clf, scaler, X: np.ndarray) -> np.ndarray:
    if X.shape[0] == 0:
        return np.zeros((0,), dtype=object)
    Xp = scaler.transform(X) if scaler is not None else X
    return np.asarray(clf.predict(Xp), dtype=object)


# -- LOSO runner --------------------------------------------------------------------------------------


def run_loso(
    data_dir,
    features_kind: str,
    classifier_kind: str,
    seed: int = 0,
    cache_root: Path = PRETRAINED_CACHE_ROOT,
    n_folds: int | None = None,
    label_policy: str = DEFAULT_LABEL_POLICY,
) -> dict:
    speaker_feats = load_features(features_kind, data_dir, cache_root)
    speaker_ids = sorted(speaker_feats.keys())
    if n_folds is not None:
        speaker_ids = speaker_ids[:n_folds]
    labels = set(dataset.vowel_set_labels(VOWEL_SET))

    frame_correct = frame_total = 0
    nuc_correct = nuc_total = 0
    utt_correct = utt_total = 0
    confusion = defaultdict(Counter)
    per_speaker = {}
    per_pitch = defaultdict(lambda: [0, 0])  # pitch condition -> [correct, total] (utterance level)
    convergence_by_fold = {}

    t_start = time.time()
    for held_out_id in speaker_ids:
        held_out = speaker_feats[held_out_id]
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        X_parts, y_parts = [], []
        for s in train_speakers:
            X, y = stacked_for(s, features_kind, label_policy)
            if X.shape[0] == 0:
                continue
            X_parts.append(X)
            y_parts.append(y)
        Xtr, ytr = np.concatenate(X_parts), np.concatenate(y_parts)

        clf, scaler, conv_info = fit_classifier(classifier_kind, Xtr, ytr, seed)
        if conv_info is not None:
            convergence_by_fold[held_out_id] = conv_info

        spk_frame_correct = spk_frame_total = 0
        spk_nuc_correct = spk_nuc_total = 0
        spk_utt_correct = spk_utt_total = 0

        for idx, (tok, feat) in enumerate(held_out.tokens_feats):
            if tok.is_calibration or tok.label not in labels:
                continue
            X_test = test_frames_for(feat, features_kind)
            if X_test.shape[0] == 0:
                continue
            frame_preds = predict_frames(clf, scaler, X_test)

            hits = frame_preds == tok.label
            frame_correct += int(hits.sum())
            frame_total += frame_preds.shape[0]
            spk_frame_correct += int(hits.sum())
            spk_frame_total += frame_preds.shape[0]

            frame_cls = held_out.frame_classes[idx]
            if len(frame_cls) == len(frame_preds):
                nuc_mask = frame_cls == "nucleus"
                n_nuc = int(nuc_mask.sum())
                nuc_total += n_nuc
                nuc_correct += int(np.sum(hits[nuc_mask]))
                spk_nuc_total += n_nuc
                spk_nuc_correct += int(np.sum(hits[nuc_mask]))

            predicted = utterance_vote([{"vowel": p} for p in frame_preds])
            is_correct = predicted == tok.label
            utt_correct += int(is_correct)
            utt_total += 1
            spk_utt_correct += int(is_correct)
            spk_utt_total += 1
            confusion[tok.label][predicted] += 1
            per_pitch[tok.pitch][0] += int(is_correct)
            per_pitch[tok.pitch][1] += 1

        per_speaker[held_out_id] = {
            "gender": held_out.gender,
            "utterance_accuracy": spk_utt_correct / spk_utt_total if spk_utt_total else None,
            "frame_accuracy_all_frames": spk_frame_correct / spk_frame_total if spk_frame_total else None,
            "nucleus_only_frame_accuracy": spk_nuc_correct / spk_nuc_total if spk_nuc_total else None,
            "n_utterances": spk_utt_total,
        }

    wall_clock_s = time.time() - t_start

    convergence_summary = None
    if classifier_kind == "svm":
        all_converged = all(v["converged"] for v in convergence_by_fold.values())
        convergence_summary = {
            "all_folds_converged": all_converged,
            "max_iter": SVM_MAX_ITER,
            "per_fold": convergence_by_fold,
        }

    report = {
        "features": features_kind,
        "classifier": classifier_kind,
        "seed": seed if classifier_kind == "mlp" else None,
        "vowel_set": VOWEL_SET,
        "label_policy": label_policy,
        "pooled_no_gender_heads": True,
        "n_speakers_total": len(speaker_feats),
        "n_folds_run": len(speaker_ids),
        "n_folds_requested_cap": n_folds,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "utterance_accuracy": utt_correct / utt_total if utt_total else None,
        "frame_accuracy_all_frames": frame_correct / frame_total if frame_total else None,
        "nucleus_only_frame_accuracy": nuc_correct / nuc_total if nuc_total else None,
        "n_utterances": utt_total,
        "n_frames_all": frame_total,
        "n_nucleus_frames": nuc_total,
        "confusion_matrix": {true: dict(preds) for true, preds in confusion.items()},
        "accuracy_by_pitch": {p: {"correct": c, "total": t, "accuracy": c / t} for p, (c, t) in per_pitch.items()},
        "per_speaker": per_speaker,
        "wall_clock_seconds": wall_clock_s,
        "convergence": convergence_summary,
    }
    return report


# -- CLI ------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--features", required=True, choices=FEATURE_KINDS)
    ap.add_argument("--classifier", required=True, choices=CLASSIFIER_KINDS)
    ap.add_argument("--seed", type=int, default=0, help="only meaningful for --classifier mlp")
    ap.add_argument("--cache-root", default=str(PRETRAINED_CACHE_ROOT),
                     help="pretrained-feature disk cache root (ignored for --features mfcc)")
    ap.add_argument("--folds", type=int, default=None,
                     help="limit LOSO to the first N speakers (sorted by id) -- SMOKE-TEST ONLY, "
                          "do not use for a reportable cell")
    ap.add_argument("--label-policy", choices=["whole", "nucleus"], default=DEFAULT_LABEL_POLICY,
                     help="TRAINING labels only; evaluation protocol is unchanged")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cache_root = Path(args.cache_root)

    print(f"[classifier_compare] features={args.features} classifier={args.classifier} "
          f"seed={args.seed} label_policy={args.label_policy} folds={args.folds or 'all(32)'}")
    report = run_loso(
        args.data, args.features, args.classifier,
        seed=args.seed, cache_root=cache_root, n_folds=args.folds, label_policy=args.label_policy,
    )

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out:
        out = Path(args.out)
    else:
        seed_suffix = f"_seed{args.seed}" if args.classifier == "mlp" else ""
        out = out_dir / f"clf_{args.features}_{args.classifier}{seed_suffix}_{ts}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    conv_note = ""
    if report["convergence"] is not None:
        conv_note = f" converged={report['convergence']['all_folds_converged']}"
    print(
        f"[classifier_compare] utterance_accuracy={report['utterance_accuracy']:.4f} "
        f"nucleus_only_frame_accuracy={report['nucleus_only_frame_accuracy']:.4f} "
        f"(n_folds={report['n_folds_run']}, n_nucleus_frames={report['n_nucleus_frames']}) "
        f"wall_clock={report['wall_clock_seconds']:.1f}s{conv_note}"
    )
    print(f"[classifier_compare] saved {out}")


if __name__ == "__main__":
    main()
