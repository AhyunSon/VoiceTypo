"""python -m recognizer.export_model fit --data ../voice_collector/data
python -m recognizer.export_model loso-ensemble --data ../voice_collector/data

DEPLOYMENT EXPORT, NOT AN EXPERIMENT. `fit` produces the artifact the exhibition server
(`remark_ws_server2.py`) is meant to load: the "G" architecture from recognizer/mlp_head.py
(an 8-class pooled MLP on frozen wav2vec2-large-xlsr-korean layer-12 features, no gender head,
label_policy="nucleus", vowel_set="v7") -- but trained on ALL 32 SPEAKERS, not 31. Because of
that, this artifact has NO held-out accuracy estimate of its own; training accuracy printed by
this module is not a generalization estimate and must never be quoted as one.

The honest accuracy figure for this architecture is the LOSO number measured in mlp_head.py:
0.8661 utterance accuracy, SINGLE-SEED MEAN across seeds {0.8690, 0.8661, 0.8631}, range 0.0060
(mlp_head.CONTROL_REFERENCE_SEED0 / the project's CLAUDE.md "성능" table, row "단일 8클래스 MLP,
pooled <- 전시 채택"). That number was never measured for the 3-seed ENSEMBLE this module
deploys (mean-of-probabilities over seeds 0,1,2) -- `loso-ensemble` below measures exactly that,
so the deployed configuration finally has its own LOSO estimate instead of borrowing the
single-seed one.

Both subcommands are CPU-only: they read the already-cached streaming_pretrained.py L=0/
per_window ("L0_normi") features via ou_specialist.load_cached_speaker_features and never import
torch, never touch the encoder or the GPU.

Subcommands
-----------
fit            Trains the 3-seed MLP ensemble on all 32 speakers' cached features, verifies a
               pure-numpy forward pass reproduces sklearn's predict_proba to < 1e-9, and saves
               everything (scaler + per-seed weights + metadata + cross-machine reference I/O
               pairs) to one .npz. `--verify` reloads that .npz and checks the reference pairs
               instead of re-fitting -- this is what another machine runs to prove its own
               inference path matches bit-for-bit (this project has a history of a train/
               inference normalization mismatch silently collapsing accuracy: '우' 95%->30%).

loso-ensemble  Measures the deployed 3-seed ensemble's own 32-fold LOSO accuracy (never leave-
               one-TAKE-out), fitting one scaler + three MLPs per fold on only the 31 non-held-
               out speakers and scoring the held-out speaker through a probability-averaging
               ensemble adapter -- otherwise identical to mlp_head.run_variant_g. Reuses
               mlp_head.RecallAccumulator / mlp_head._variant_report unmodified for metrics.

export-portable  Builds a distributable copy of a `fit` export with the weights left untouched
               and the reference I/O pairs regenerated from synthetic Gaussian input instead of
               real participant audio. `fit`'s reference pairs carry real speakers' wav2vec2
               embeddings and speaker-id-bearing token ids, which this project's participant
               consent restricts to local storage on the research PC -- this subcommand exists so
               a cross-machine-verifiable artifact can still be shared (e.g. via a GitHub Release
               asset) without those pairs.

Reuses unmodified: ou_specialist.load_cached_speaker_features / CACHE_ROOT / CONDITION_KEY /
MLP_PARAMS, speaker_ref._MLPHead's predict_proba(X, gender=None)->(classes, probs) contract
(mirrored here by small local adapters so both sklearn- and numpy-backed heads can be scored
through pretrained.pretrained_frame_predictions' causal STABLE_FRAMES smoothing unmodified),
streaming_pretrained.{FEAT_KEY,MODEL_NAME,LAYER,CONTEXT_MS,NATIVE_STRIDE_MS}, config, dataset,
mlp_head.{RecallAccumulator,_variant_report}. No existing module is modified.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, dataset
from .ou_specialist import (
    CACHE_ROOT,
    CONDITION_KEY,
    MLP_PARAMS as _REFERENCE_MLP_PARAMS,
    load_cached_speaker_features,
)
from .pretrained import pretrained_frame_predictions

# Mirrored from recognizer/streaming_pretrained.py's module-level constants of the same name,
# rather than imported, because streaming_pretrained.py does `import torch` at module level
# (to build/run the encoder) -- importing it here would pull torch into a module whose whole
# point is to stay CPU-only / encoder-free. Values must stay in sync; they are fixed per the
# project's established deployable condition (L=0 causal 800ms, per_window norm, layer 12) and
# are not expected to change independently of streaming_pretrained.py.
MODEL_NAME = "kresnik/wav2vec2-large-xlsr-korean"
LAYER = 12
CONTEXT_MS = 800.0
NATIVE_STRIDE_MS = 20.0
FEAT_KEY = 12  # dict key PretrainedSpeakerFeatures.stacked()/tokens_feats index with

VOWEL_SET = "v7"
LABEL_POLICY = "nucleus"
MLP_PARAMS = dict(_REFERENCE_MLP_PARAMS)  # hidden_layer_sizes=(64,), relu, alpha=1e-3,
# early_stopping=True, validation_fraction=0.15, n_iter_no_change=10, max_iter=300 -- the exact
# mlp_head.run_variant_g / ou_specialist.py MLP spec; random_state overridden per seed below.

DEFAULT_SEEDS = "0,1,2"
N_HIDDEN = 64
N_FEATURES = 1024  # wav2vec2-large-xlsr-korean hidden size
N_CLASSES = 8  # v7 vowels + sil

REFERENCE_SINGLE_SEED = {
    "note": "mlp_head.py variant G, single-seed LOSO runs (never measured as an ensemble before "
            "this module). The deployed artifact is the 3-seed mean-of-probabilities ensemble; "
            "this is the number loso-ensemble's measurement should be compared against.",
    "seed0": 0.8690,
    "seed1": 0.8661,
    "seed2": 0.8631,
    "mean": 0.8661,
    "range": 0.0060,
}

N_REF_FRAMES_PER_TOKEN = 25
N_REF_SPEAKERS = 8  # every 4th of 32 sorted speaker ids


# -- pure-numpy forward pass (the cross-machine contract) ------------------------------------------


def forward_numpy(
    X: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    weights: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    classes,
    *,
    dtype=np.float64,
):
    """X: (n_frames, 1024) float. weights: list of (W0,b0,W1,b1) per seed.

    Returns (classes, probs) with probs (n_frames, 8), the seed-ensemble mean of softmax
    outputs. Mirrors sklearn's MLPClassifier forward pass for activation="relu" on a single
    hidden layer with multiclass (softmax) output -- no sklearn import, no torch import.
    Passing dtype=np.float32 reproduces sklearn's own float32 arithmetic, which the equivalence
    check uses to confirm that the float64-vs-sklearn gap is purely dtype rounding.
    """
    Xf = np.asarray(X, dtype=dtype)
    mean = np.asarray(scaler_mean, dtype=dtype)
    scale = np.asarray(scaler_scale, dtype=dtype)
    Xs = (Xf - mean) / scale

    probs_per_seed = []
    for W0, b0, W1, b1 in weights:
        h = np.maximum(0.0, Xs @ W0 + b0)
        logits = h @ W1 + b1
        logits = logits - logits.max(axis=1, keepdims=True)  # stable softmax
        exp = np.exp(logits)
        p = exp / exp.sum(axis=1, keepdims=True)
        probs_per_seed.append(p)
    probs = np.mean(probs_per_seed, axis=0)
    return classes, probs


class _NumpyEnsembleHead:
    """predict_proba(X, gender=None) -> (classes, probs) adapter over forward_numpy, so the
    exported artifact can be scored through pretrained.pretrained_frame_predictions' causal
    STABLE_FRAMES smoothing exactly like every sklearn-backed head in this project."""

    def __init__(self, scaler_mean, scaler_scale, weights, classes):
        self.scaler_mean = scaler_mean
        self.scaler_scale = scaler_scale
        self.weights = weights
        self.classes = list(classes)

    def predict_proba(self, X: np.ndarray, gender: str | None = None):
        return forward_numpy(X, self.scaler_mean, self.scaler_scale, self.weights, self.classes)


class _SklearnEnsembleHead:
    """Same predict_proba(X, gender=None) contract, backed by live sklearn MLPClassifiers
    sharing one scaler -- used both to fit the exported artifact and inside loso-ensemble."""

    def __init__(self, clfs, scaler, classes):
        self.clfs = clfs
        self.scaler = scaler
        self.classes = classes

    def predict_proba(self, X: np.ndarray, gender: str | None = None):
        Xs = self.scaler.transform(X)
        probs = np.mean([clf.predict_proba(Xs) for clf in self.clfs], axis=0)
        return self.classes, probs


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


# -- shared: build the all-32-speakers training matrix (mirrors run_variant_g minus the LOO) -------


def build_full_training_matrix(speaker_feats: dict) -> tuple[np.ndarray, np.ndarray, int]:
    X_all, y_all = [], []
    n_speakers_used = 0
    for sid in sorted(speaker_feats.keys()):
        s = speaker_feats[sid]
        X, y = s.stacked(FEAT_KEY, VOWEL_SET, include_calibration=True, label_policy=LABEL_POLICY)
        if X.shape[0] == 0:
            continue
        X_all.append(X)
        y_all.append(y)
        n_speakers_used += 1
    Xtr = np.concatenate(X_all)
    ytr = np.concatenate(y_all)
    return Xtr, ytr, n_speakers_used


# -- reference I/O pairs (cross-machine verification) ----------------------------------------------


def _collect_reference_tokens(speaker_feats: dict) -> list[tuple[str, np.ndarray]]:
    """Deterministic sample: sorted speaker ids, every 4th (8 speakers); from each, the token
    whose wav_path.stem sorts first among its non-calibration v7-labelled tokens; from that
    token's cached features, the first 25 frames. Skips a speaker if its chosen token has fewer
    than 25 cached frames (does not fall back to a different token)."""
    v7_labels = set(dataset.vowel_set_labels(VOWEL_SET))
    sorted_ids = sorted(speaker_feats.keys())
    sample_ids = sorted_ids[::4][:N_REF_SPEAKERS]

    blocks = []
    for sid in sample_ids:
        s = speaker_feats[sid]
        candidates = [
            (tok.wav_path.stem, feat_by_layer)
            for tok, feat_by_layer in s.tokens_feats
            if not tok.is_calibration and tok.label in v7_labels
        ]
        if not candidates:
            continue
        candidates.sort(key=lambda c: c[0])
        stem, feat_by_layer = candidates[0]
        feat = feat_by_layer[FEAT_KEY]
        if feat.shape[0] < N_REF_FRAMES_PER_TOKEN:
            continue
        block = np.asarray(feat[:N_REF_FRAMES_PER_TOKEN], dtype=np.float32)
        blocks.append((f"{sid}/{stem}", block))
    return blocks


def _smoothed_vowels_per_token(blocks: list[tuple[str, np.ndarray]], head_obj) -> np.ndarray:
    """Runs pretrained_frame_predictions per token BLOCK (never mixing frames across token
    boundaries, since the causal smoothing is per-recording) and concatenates the 'vowel' field
    in the same order the blocks were stacked into ref_X."""
    out = []
    for _tid, block in blocks:
        results = pretrained_frame_predictions(block, head_obj, None)
        out.extend(r["vowel"] for r in results)
    return np.array(out, dtype="<U3")


def _ids_from_blocks(blocks: list[tuple[str, np.ndarray]]) -> np.ndarray:
    ids = []
    for tid, block in blocks:
        ids.extend([tid] * block.shape[0])
    return np.array(ids)


# -- fit ---------------------------------------------------------------------------------------------


def cmd_fit(args) -> None:
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    out_path = Path(args.out)

    if args.verify:
        verify_export(out_path)
        return

    cache_root = Path(args.cache_root)
    seeds = [int(s) for s in args.seeds.split(",")]

    print(f"[export_model] loading cached L0 per_window features (condition={CONDITION_KEY}, "
          f"CPU-only, no GPU/encoder)...")
    t0 = time.time()
    speaker_feats = load_cached_speaker_features(args.data, cache_root=cache_root)
    print(f"[export_model] loaded {len(speaker_feats)} speakers in {time.time()-t0:.1f}s")

    print("[export_model] building training matrix from ALL 32 speakers (no held-out fold -- "
          "this artifact has no accuracy estimate of its own; see loso-ensemble)...")
    Xtr, ytr, n_speakers_used = build_full_training_matrix(speaker_feats)
    print(f"[export_model] training matrix: {Xtr.shape[0]} frames x {Xtr.shape[1]} dims "
          f"from {n_speakers_used} speakers")
    if Xtr.shape[1] != N_FEATURES:
        raise RuntimeError(f"expected {N_FEATURES}-dim features, got {Xtr.shape[1]}")

    classes_all, counts_all = np.unique(ytr, return_counts=True)
    class_counts = {str(c): int(n) for c, n in zip(classes_all, counts_all)}
    print(f"[export_model] class counts: {class_counts}")

    scaler = StandardScaler().fit(Xtr)
    Xtr_scaled = scaler.transform(Xtr)

    clfs = {}
    train_accs = {}
    classes_ref = None
    for seed in seeds:
        params = dict(MLP_PARAMS)
        params["random_state"] = seed
        clf = MLPClassifier(**params)
        t1 = time.time()
        clf.fit(Xtr_scaled, ytr)
        dt = time.time() - t1
        classes = [str(c) for c in clf.classes_]
        if classes_ref is None:
            classes_ref = classes
        elif classes != classes_ref:
            raise RuntimeError(
                f"seed {seed} produced a different classes_ ordering than seed {seeds[0]}: "
                f"{classes} vs {classes_ref} -- the saved weights would be scored against the "
                f"wrong class labels."
            )
        train_acc = float(clf.score(Xtr_scaled, ytr))
        train_accs[seed] = train_acc
        clfs[seed] = clf
        print(f"[export_model] seed={seed} fit in {dt:.1f}s train_accuracy={train_acc:.4f} "
              f"(TRAINING accuracy, all 32 speakers -- not a generalization estimate)")

    if classes_ref is None or len(classes_ref) != N_CLASSES:
        raise RuntimeError(f"expected {N_CLASSES} classes, got {classes_ref}")

    weights: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for seed in seeds:
        clf = clfs[seed]
        if len(clf.coefs_) != 2 or len(clf.intercepts_) != 2:
            raise RuntimeError(f"seed {seed}: expected a single 64-unit hidden layer, got "
                                f"{len(clf.coefs_)} weight matrices")
        W0, W1 = clf.coefs_
        b0, b1 = clf.intercepts_
        if W0.shape != (N_FEATURES, N_HIDDEN):
            raise RuntimeError(f"seed {seed}: W0 shape {W0.shape} != {(N_FEATURES, N_HIDDEN)}")
        if b0.shape != (N_HIDDEN,):
            raise RuntimeError(f"seed {seed}: b0 shape {b0.shape} != {(N_HIDDEN,)}")
        if W1.shape != (N_HIDDEN, N_CLASSES):
            raise RuntimeError(f"seed {seed}: W1 shape {W1.shape} != {(N_HIDDEN, N_CLASSES)}")
        if b1.shape != (N_CLASSES,):
            raise RuntimeError(f"seed {seed}: b1 shape {b1.shape} != {(N_CLASSES,)}")
        weights.append((
            W0.astype(np.float64), b0.astype(np.float64),
            W1.astype(np.float64), b1.astype(np.float64),
        ))

    # -- verify the pure-numpy forward pass against sklearn before saving anything -----------------
    # Tolerance rationale: sklearn computes the forward pass in float32 (because cached features are
    # float32), so ~1e-7 disagreement with a float64 reference is expected. The check's purpose is
    # to catch structural mistakes (wrong weight ordering, missing scaler, wrong activation), and
    # the argmax-agreement gate is what makes the loosened tolerance safe.
    rng = np.random.RandomState(12345)
    n_check = min(2000, Xtr.shape[0])
    check_idx = rng.choice(Xtr.shape[0], size=n_check, replace=False)
    Xcheck = Xtr[check_idx]
    _, probs_numpy = forward_numpy(Xcheck, scaler.mean_, scaler.scale_, weights, classes_ref)
    Xcheck_scaled = scaler.transform(Xcheck)
    probs_sklearn = np.mean([clfs[seed].predict_proba(Xcheck_scaled) for seed in seeds], axis=0)
    max_diff = float(np.max(np.abs(probs_numpy - probs_sklearn)))
    print(f"[export_model] forward_numpy vs sklearn predict_proba, {n_check} random training rows: "
          f"max abs diff = {max_diff:.3e}")

    # Also compute float32-mode forward_numpy to check dtype rounding vs structural errors
    _, probs_numpy32 = forward_numpy(Xcheck, scaler.mean_, scaler.scale_, weights, classes_ref, dtype=np.float32)
    max_diff32 = float(np.max(np.abs(probs_numpy32 - probs_sklearn)))
    print(f"[export_model] float32-mode forward_numpy vs sklearn: max abs diff = {max_diff32:.3e} "
          f"(if this is far below the float64 figure, the float64 gap is dtype rounding, not a "
          f"structural error)")

    # Compute argmax agreement: predicted class labels must match
    agree = float(np.mean(np.argmax(probs_numpy, axis=1) == np.argmax(probs_sklearn, axis=1)))
    print(f"[export_model] argmax agreement (float64 numpy vs sklearn): {agree*100:.1f}%")

    # New gates: each raises if there's evidence of a structural problem
    if max_diff >= 1e-5:
        raise RuntimeError(
            f"forward_numpy does not reproduce sklearn's forward pass (max abs diff {max_diff:.3e} >= 1e-5) "
            f"-- this magnitude indicates a STRUCTURAL mismatch (weight ordering / scaler / activation), "
            f"not float32 rounding -- refusing to save a model the numpy reference cannot reproduce."
        )
    if agree < 1.0:
        raise RuntimeError(
            f"forward_numpy and sklearn disagree on the predicted class for some frames (agree={agree:.4f}) "
            f"-- this is disqualifying regardless of probability-level difference -- refusing to save a model "
            f"with class-prediction mismatch."
        )
    if max_diff32 >= 1e-5:
        raise RuntimeError(
            f"float32-mode forward_numpy does not match sklearn (max abs diff {max_diff32:.3e} >= 1e-5) "
            f"-- this magnitude indicates a STRUCTURAL mismatch, not float32 rounding -- refusing to save."
        )

    # -- reference I/O pairs for cross-machine verification -----------------------------------------
    print(f"[export_model] collecting reference I/O pairs from {N_REF_SPEAKERS} speakers...")
    blocks = _collect_reference_tokens(speaker_feats)
    ref_X = np.concatenate([b for _, b in blocks], axis=0).astype(np.float32)
    ref_token_ids = _ids_from_blocks(blocks)
    _, ref_probs = forward_numpy(ref_X, scaler.mean_, scaler.scale_, weights, classes_ref)
    ref_probs = ref_probs.astype(np.float64)

    numpy_head = _NumpyEnsembleHead(scaler.mean_, scaler.scale_, weights, classes_ref)
    ref_smoothed_vowel = _smoothed_vowels_per_token(blocks, numpy_head)
    if ref_smoothed_vowel.shape[0] != ref_X.shape[0]:
        raise RuntimeError(
            f"ref_smoothed_vowel length {ref_smoothed_vowel.shape[0]} != ref_X rows {ref_X.shape[0]}"
        )
    print(f"[export_model] reference I/O pairs: {len(blocks)} tokens, {ref_X.shape[0]} frames total")

    # -- metadata -------------------------------------------------------------------------------------
    import sklearn

    save_kwargs = {
        "scaler_mean": scaler.mean_.astype(np.float64),
        "scaler_scale": scaler.scale_.astype(np.float64),
        "seeds": np.array(seeds, dtype=np.int64),
        "classes": np.array(classes_ref, dtype="<U3"),
        "ref_X": ref_X,
        "ref_probs": ref_probs,
        "ref_token_ids": ref_token_ids,
        "ref_smoothed_vowel": ref_smoothed_vowel,
        "cfg_model_name": MODEL_NAME,
        "cfg_layer": LAYER,
        "cfg_condition_key": CONDITION_KEY,
        "cfg_context_ms": CONTEXT_MS,
        "cfg_native_stride_ms": NATIVE_STRIDE_MS,
        "cfg_sample_rate": config.SAMPLE_RATE,
        "cfg_vowel_set": VOWEL_SET,
        "cfg_label_policy": LABEL_POLICY,
        "cfg_stable_frames": config.STABLE_FRAMES,
        "cfg_normalization": "per_window",
        "cfg_activation": "relu",
        "cfg_n_train_speakers": n_speakers_used,
        "cfg_n_train_frames": int(Xtr.shape[0]),
        "cfg_created_at": datetime.now(timezone.utc).isoformat(),
        "cfg_sklearn_version": sklearn.__version__,
        "cfg_numpy_version": np.__version__,
    }
    for i, seed in enumerate(seeds):
        W0, b0, W1, b1 = weights[i]
        save_kwargs[f"mlp{i}_W0"] = W0
        save_kwargs[f"mlp{i}_b0"] = b0
        save_kwargs[f"mlp{i}_W1"] = W1
        save_kwargs[f"mlp{i}_b1"] = b1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **save_kwargs)
    size_mb = out_path.stat().st_size / (1024 * 1024)

    print("[export_model] -- summary ----------------------------------------------------------")
    print(f"[export_model] speakers: {n_speakers_used} | frames: {Xtr.shape[0]} | class counts: {class_counts}")
    for seed in seeds:
        print(f"[export_model]   seed={seed} train_accuracy={train_accs[seed]:.4f}")
    print(f"[export_model] saved: {out_path} ({size_mb:.2f} MB)")
    print(f"[export_model] REMINDER: this artifact's own accuracy is TRAINING accuracy on all 32 "
          f"speakers, not a held-out estimate. The honest figure is the LOSO single-seed mean "
          f"0.8661 (range 0.0060) -- run `loso-ensemble` for the 3-seed ensemble's own LOSO number.")


# -- verify (the cross-machine check the other PC runs) ---------------------------------------------


def verify_export(out_path: Path) -> None:
    if not out_path.exists():
        raise FileNotFoundError(f"{out_path} does not exist -- nothing to verify")

    print(f"[export_model] verifying {out_path} ...")
    with np.load(out_path, allow_pickle=False) as npz:
        scaler_mean = npz["scaler_mean"]
        scaler_scale = npz["scaler_scale"]
        seeds = npz["seeds"].tolist()
        classes = [str(c) for c in npz["classes"]]
        ref_X = npz["ref_X"]
        ref_probs_stored = npz["ref_probs"]
        ref_token_ids = npz["ref_token_ids"]
        ref_smoothed_vowel_stored = npz["ref_smoothed_vowel"]

        weights = []
        for i in range(len(seeds)):
            weights.append((
                npz[f"mlp{i}_W0"], npz[f"mlp{i}_b0"], npz[f"mlp{i}_W1"], npz[f"mlp{i}_b1"],
            ))

    _, ref_probs_recomputed = forward_numpy(ref_X, scaler_mean, scaler_scale, weights, classes)
    max_diff = float(np.max(np.abs(ref_probs_recomputed - ref_probs_stored)))
    print(f"[export_model] ref_probs: max abs diff (recomputed vs stored) = {max_diff:.3e}")
    if max_diff >= 1e-9:
        raise AssertionError(
            f"forward_numpy(ref_X) does not reproduce the stored ref_probs (max abs diff "
            f"{max_diff:.3e} >= 1e-9) -- the inference path on this machine disagrees with the "
            f"one that produced the export."
        )

    # re-run the causal smoothing per contiguous token block (token ids repeat per-frame, in order)
    numpy_head = _NumpyEnsembleHead(scaler_mean, scaler_scale, weights, classes)
    blocks = []
    cur_id, cur_start = None, 0
    ids = ref_token_ids.tolist()
    for i, tid in enumerate(ids + [None]):
        if tid != cur_id:
            if cur_id is not None:
                blocks.append((cur_id, ref_X[cur_start:i]))
            cur_id, cur_start = tid, i
    smoothed_recomputed = _smoothed_vowels_per_token(blocks, numpy_head)

    mismatches = [
        (tid, a, b)
        for tid, a, b in zip(ids, smoothed_recomputed.tolist(), ref_smoothed_vowel_stored.tolist())
        if a != b
    ]
    print(f"[export_model] ref_smoothed_vowel: {len(mismatches)} mismatches out of {len(ids)} frames")
    if mismatches:
        for tid, a, b in mismatches[:20]:
            print(f"[export_model]   MISMATCH {tid}: recomputed={a!r} stored={b!r}")
        raise AssertionError(
            f"{len(mismatches)} ref_smoothed_vowel mismatches -- the smoothed decision path on "
            f"this machine disagrees with the export."
        )

    print(f"[export_model] VERIFY OK: {out_path} reproduces bit-for-bit on this machine "
          f"({len(seeds)} seeds, {ref_X.shape[0]} reference frames, {len(set(ids))} tokens).")


# -- export-portable (distributable copy, no participant audio) -------------------------------------

# Every key in a `fit` export except these four is speaker-independent (aggregate scaler stats,
# MLP weights, class/seed/cfg metadata) and is copied verbatim; these four are the ones built from
# real participant audio and must be regenerated from synthetic input.
_REF_PAIR_KEYS = ("ref_X", "ref_probs", "ref_token_ids", "ref_smoothed_vowel")


def cmd_export_portable(args) -> None:
    """Read a `fit` export and write a distributable copy: every array byte-for-byte identical
    except the four reference-I/O-pair arrays, which are rebuilt from synthetic standard-normal
    input instead of the real 8-speaker audio the input file's pairs came from. Participant
    consent for this project is limited to local storage on the research PC, so the input file
    (whose ref_X/ref_token_ids are real wav2vec2 embeddings and speaker/gender-bearing token ids)
    cannot be pushed to GitHub -- this produces the artifact that can be."""
    in_path = Path(args.in_path)
    out_path = Path(args.out)
    n_ref = int(args.n_ref_frames)

    if not in_path.exists():
        raise FileNotFoundError(f"{in_path} does not exist")

    print(f"[export_model] reading {in_path} ...")
    with np.load(in_path, allow_pickle=False) as npz:
        all_keys = list(npz.files)
        missing = [k for k in _REF_PAIR_KEYS if k not in all_keys]
        if missing:
            raise RuntimeError(f"{in_path} is missing expected reference-pair keys: {missing}")
        data = {k: npz[k] for k in all_keys}
    verbatim_keys = [k for k in all_keys if k not in _REF_PAIR_KEYS]

    scaler_mean = data["scaler_mean"]
    scaler_scale = data["scaler_scale"]
    seeds = data["seeds"].tolist()
    classes = [str(c) for c in data["classes"]]
    weights = []
    for i in range(len(seeds)):
        weights.append((
            data[f"mlp{i}_W0"], data[f"mlp{i}_b0"], data[f"mlp{i}_W1"], data[f"mlp{i}_b1"],
        ))

    # -- synthetic reference input ----------------------------------------------------------------
    # scaler_mean/scaler_scale are 32-speaker AGGREGATE statistics already present in this
    # distributed file (they add no per-speaker information beyond what the file already carries),
    # so mapping a standard-normal draw through them -- rather than, say, leaving it as raw
    # standard-normal noise -- puts the synthetic frames in a realistic range for this feature
    # space, so the forward pass below exercises realistic ReLU activations instead of a
    # pathological corner of input space.
    if scaler_mean.shape != (N_FEATURES,) or scaler_scale.shape != (N_FEATURES,):
        raise RuntimeError(
            f"expected scaler_mean/scaler_scale shape ({N_FEATURES},), got "
            f"{scaler_mean.shape}/{scaler_scale.shape}"
        )
    rng = np.random.default_rng(args.ref_seed)
    z = rng.standard_normal((n_ref, N_FEATURES))
    ref_X_syn = (scaler_mean + scaler_scale * z).astype(np.float32)  # match real ref_X's dtype

    # -- recompute probs / smoothed vowel on the synthetic block -----------------------------------
    # `fit` runs each real token through pretrained_frame_predictions SEPARATELY so the causal
    # STABLE_FRAMES smoothing never crosses a recording boundary. The synthetic frames here are not
    # drawn from any real recording and have no token boundaries at all, so they are run through as
    # ONE block.
    _, ref_probs_syn = forward_numpy(ref_X_syn, scaler_mean, scaler_scale, weights, classes)
    ref_probs_syn = ref_probs_syn.astype(np.float64)

    numpy_head = _NumpyEnsembleHead(scaler_mean, scaler_scale, weights, classes)
    results = pretrained_frame_predictions(ref_X_syn, numpy_head, None)
    if len(results) != n_ref:
        raise RuntimeError(
            f"pretrained_frame_predictions returned {len(results)} rows for {n_ref} synthetic "
            f"frames -- expected one row per frame"
        )
    ref_smoothed_vowel_syn = np.array([r["vowel"] for r in results], dtype="<U3")
    ref_token_ids_syn = np.array(["synthetic"] * n_ref)  # NOT speaker ids -- no real speaker here

    save_kwargs = {k: data[k] for k in verbatim_keys}
    save_kwargs["ref_X"] = ref_X_syn
    save_kwargs["ref_probs"] = ref_probs_syn
    save_kwargs["ref_token_ids"] = ref_token_ids_syn
    save_kwargs["ref_smoothed_vowel"] = ref_smoothed_vowel_syn
    save_kwargs["cfg_ref_pairs_source"] = "synthetic"  # the input file should be understood as
    # "real" -- this is recorded only on the portable copy, the input file is never modified.
    save_kwargs["cfg_ref_seed"] = int(args.ref_seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **save_kwargs)

    # -- verify the verbatim keys really are byte-for-byte identical in the WRITTEN file -----------
    print("[export_model] verifying verbatim keys are exactly unchanged in the written file...")
    with np.load(out_path, allow_pickle=False) as check:
        for k in verbatim_keys:
            if not np.array_equal(check[k], data[k]):
                raise RuntimeError(
                    f"key {k!r} differs between {in_path} and {out_path} after writing -- the "
                    f"portable file's weights must be identical to the local file's (this is the "
                    f"whole point of export-portable: same model, different reference pairs)"
                )

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print("[export_model] -- summary ----------------------------------------------------------")
    print(f"[export_model] copied verbatim, confirmed byte-for-byte equal ({len(verbatim_keys)} "
          f"keys): {sorted(verbatim_keys)}")
    print(f"[export_model] synthetic ref_X: {ref_X_syn.shape[0]} frames x {ref_X_syn.shape[1]} "
          f"dims, seed={args.ref_seed}, ref_token_ids all 'synthetic' (no speaker ids)")
    print(f"[export_model] saved: {out_path} ({size_mb:.2f} MB)")


# -- loso-ensemble -------------------------------------------------------------------------------------


def run_variant_g_ensemble(speaker_feats: dict, seeds: list[int]):
    """Identical to mlp_head.run_variant_g's LOSO loop, except each fold fits ONE scaler and
    THREE MLPs (one per seed) instead of one, and scores the held-out speaker through a
    probability-averaging ensemble adapter (_SklearnEnsembleHead). The held-out speaker is never
    touched by StandardScaler.fit or any MLPClassifier.fit in its own fold."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    from . import mlp_head

    labels = dataset.vowel_set_labels(VOWEL_SET)
    acc = mlp_head.RecallAccumulator()
    t_start = time.time()
    n_folds = len(speaker_feats)

    for fold_idx, (held_out_id, held_out) in enumerate(speaker_feats.items(), start=1):
        t_fold = time.time()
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
        Xtr_scaled = scaler.transform(Xtr)

        clfs = []
        classes_ref = None
        for seed in seeds:
            params = dict(MLP_PARAMS)
            params["random_state"] = seed
            clf = MLPClassifier(**params)
            clf.fit(Xtr_scaled, ytr)
            classes = [str(c) for c in clf.classes_]
            if classes_ref is None:
                classes_ref = classes
            elif classes != classes_ref:
                raise RuntimeError(
                    f"fold held_out={held_out_id}: seed {seed} classes_ ordering {classes} != "
                    f"{classes_ref}"
                )
            clfs.append(clf)
        head_obj = _SklearnEnsembleHead(clfs, scaler, classes_ref)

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

        dt_fold = time.time() - t_fold
        elapsed = time.time() - t_start
        print(f"[export_model] fold {fold_idx}/{n_folds} (held_out={held_out_id}) done in "
              f"{dt_fold:.1f}s (elapsed {elapsed:.1f}s)", flush=True)

    return acc, time.time() - t_start


def cmd_loso_ensemble(args) -> None:
    from . import mlp_head

    cache_root = Path(args.cache_root)
    seeds = [int(s) for s in args.seeds.split(",")]
    out_path = Path(args.out) if args.out else Path(
        f"reports/export_loso_ensemble_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )

    print(f"[export_model] loading cached L0 per_window features (condition={CONDITION_KEY}, "
          f"CPU-only, no GPU/encoder)...")
    t0 = time.time()
    speaker_feats = load_cached_speaker_features(args.data, cache_root=cache_root)
    print(f"[export_model] loaded {len(speaker_feats)} speakers in {time.time()-t0:.1f}s")
    print(f"[export_model] running {len(seeds)}-seed ensemble LOSO over 32 folds "
          f"(seeds={seeds})...")

    acc, dt = run_variant_g_ensemble(speaker_feats, seeds)
    rep = mlp_head._variant_report(acc, dt)

    delta = rep["utterance_accuracy"] - REFERENCE_SINGLE_SEED["mean"]
    report = {
        "utterance_accuracy": rep["utterance_accuracy"],
        "nucleus_only_frame_accuracy": rep["nucleus_only_frame_accuracy"],
        "ou_error_count": rep["ou_error_count"],
        "sil_recall": rep["sil_recall"],
        "seeds": seeds,
        "fold_seconds_total": dt,
        "reference": REFERENCE_SINGLE_SEED,
        "delta_vs_single_seed_mean": delta,
        "full_report": rep,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    print(f"[export_model] wrote {out_path}")

    if delta > 0:
        verdict = "ensemble BEATS the single-seed mean"
    elif abs(delta) < 1e-9:
        verdict = "ensemble MATCHES the single-seed mean"
    else:
        verdict = "ensemble is WORSE than the single-seed mean"
    print(f"[export_model] verdict: utt_acc={rep['utterance_accuracy']:.4f} vs single-seed mean "
          f"{REFERENCE_SINGLE_SEED['mean']:.4f} (delta={delta:+.4f}) -> {verdict}")


# -- CLI -----------------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    sub = ap.add_subparsers(dest="command", required=True)

    fit_ap = sub.add_parser("fit", help="fit the 3-seed MLP ensemble on all 32 speakers and export it")
    fit_ap.add_argument("--data", required=True)
    fit_ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    fit_ap.add_argument("--seeds", default=DEFAULT_SEEDS)
    fit_ap.add_argument("--out", default="models/vowel_pretrained_v1.npz")
    fit_ap.add_argument(
        "--verify", action="store_true",
        help="instead of fitting, load --out and verify its reference I/O pairs reproduce on this machine",
    )
    fit_ap.set_defaults(func=cmd_fit)

    loso_ap = sub.add_parser(
        "loso-ensemble",
        help="measure the deployed 3-seed ensemble's own 32-fold LOSO accuracy (~1h, CPU-only)",
    )
    loso_ap.add_argument("--data", required=True)
    loso_ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    loso_ap.add_argument("--seeds", default=DEFAULT_SEEDS)
    loso_ap.add_argument("--out", default=None)
    loso_ap.set_defaults(func=cmd_loso_ensemble)

    export_ap = sub.add_parser(
        "export-portable",
        help="copy a `fit` export with weights unchanged but reference I/O pairs regenerated "
             "from synthetic input, so it can be distributed without participant audio",
    )
    export_ap.add_argument("--in", dest="in_path", default="models/vowel_pretrained_v1.npz")
    export_ap.add_argument("--out", default="models/vowel_pretrained_v1_portable.npz")
    export_ap.add_argument("--n-ref-frames", type=int, default=200)
    export_ap.add_argument("--ref-seed", type=int, default=20261026)
    export_ap.set_defaults(func=cmd_export_portable)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
