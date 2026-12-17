"""python -m recognizer.gating --data ../voice_collector/data [--frames {all,nucleus}]

Confident-error / coverage analysis for the bubble-visualization installation's commit-vs-abstain
decision (see task framing for the full rationale). The installation falls back to an abstract
swirl whenever the recognizer abstains; it only hurts the installation when the recognizer
COMMITS to a vowel and that vowel is WRONG. So the metric this module optimizes visibility into is:

    confident-error rate = (# frames where the system commits AND is wrong) / (# all frames)

traded against coverage = (# frames where the system commits) / (# all frames).

Three decision rules are swept, all CPU-only / LDA path (label_policy="nucleus", the current best
config -- 0.7842 utterance accuracy, 32-speaker LOSO):

  1. global confidence threshold on stable_conf
  2. global margin threshold on margin = stable_conf - runner_up_conf
  3. pair-aware margin rule: demand a bigger margin when {predicted, runner_up} is a known
     confusable pair ({o,u}, {a,eo}, {eu,u}, {e,eu}); a smaller margin otherwise.

Mechanically this parallels confidence.py's LOSO fold loop (train on all other speakers, evaluate
the held-out speaker's own non-calibration recordings using their own ref_rms/gender head) --
re-run rather than imported, same reasoning as confidence.py's own docstring: evaluate.run_loso
and confidence.collect_loso_frames only return aggregates/conf+pred+true, not the margin/
runner_up/per-recording-ordered records this analysis needs. LOSO is the only conclusion basis for
this project (see evaluate.py) -- same here.

-- DENOMINATOR: --frames {all,nucleus} --

  "all" (default, the project's original accuracy-eval convention, kept for exact reproducibility
  of earlier gating runs): every frame of every evaluated recording is scored, including the
  recording's own lead-in/lead-out silence. This was discovered to be the WRONG denominator for
  THIS metric: a ~4.5s vowel recording's voiced nucleus is only ~3.5s, so ~22% of its frames are
  real silence where the model (trained with label_policy="nucleus") correctly predicts "sil" --
  scoring those against the recording's vowel label manufactures fake "confident errors" (most of
  the ~67.8k found in the original run were exactly this: u->sil, o->sil, etc. near recording
  edges) that have nothing to do with the installation's actual failure mode (showing the WRONG
  vowel while the visitor is voicing one).

  "nucleus": only frames classified "nucleus" by nucleus.classify_frames (the same per-frame
  classifier the label_policy="nucleus" training fix uses) are scored; "silence" and "transition"
  frames are dropped from the metric entirely, and only vowel recordings (not tok.is_silence, not
  tok.is_calibration) contribute. This is the corrected denominator for the confident-error /
  coverage tradeoff -- it measures what the artist actually cares about.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, dataset
from .model import VowelModel
from .pipeline import build_all_speaker_features, load_wav_mono
from .streaming import batch_proba

VOWEL_SET = "v7"
HEAD = "gender"
DEVICE = "all"
LABEL_POLICY = "nucleus"

# Unordered confusable pairs identified from the error inventory (o<->u, a<->eo, eu<->u, e<->eu
# together hold 56.6% + a significant fourth-pair share of all LDA+nucleus errors).
CONFUSABLE_PAIRS = frozenset(
    frozenset(p) for p in (("o", "u"), ("a", "eo"), ("eu", "u"), ("e", "eu"))
)

CONF_THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30..0.95
MARGIN_THRESHOLDS = [round(0.00 + 0.05 * i, 2) for i in range(13)]  # 0.00..0.60
M_PAIR_GRID = [round(0.1 + 0.1 * i, 1) for i in range(6)]  # 0.1..0.6
M_OTHER_GRID = [0.0, 0.1, 0.2]

# matched-coverage targets: the "all"-frames mode keeps the original target list (exact
# reproducibility of earlier runs); the "nucleus"-frames mode uses the task's explicit
# 50/60/70/80/90% list.
MATCHED_COVERAGE_TARGETS_ALL = [0.5, 0.6, 0.7, 0.8]
MATCHED_COVERAGE_TARGETS_NUCLEUS = [0.5, 0.6, 0.7, 0.8, 0.9]

SUSTAINED_RUN_MIN = 10  # frames (100ms at 10ms hop)
SUSTAINED_COVERAGE_TARGETS_ALL = [0.7]
SUSTAINED_COVERAGE_TARGETS_NUCLEUS = [0.7, 0.9]

# Pair-merge-bound configurations for item 4 (nucleus-frames mode only). Cumulative, matching the
# task's utterance-level reference sequence (0.8363 / 0.8378 / 0.8899 / 0.9137 for the first four).
PAIR_MERGE_CONFIGS = [
    ("o,u", [("o", "u")]),
    ("a,eo", [("a", "eo")]),
    ("o,u + a,eo", [("o", "u"), ("a", "eo")]),
    ("o,u + a,eo + eu,u", [("o", "u"), ("a", "eo"), ("eu", "u")]),
    ("o,u + a,eo + eu,u + e,eu", [("o", "u"), ("a", "eo"), ("eu", "u"), ("e", "eu")]),
]


# -- data collection ------------------------------------------------------------------------------


def collect_loso_records(
    data_dir,
    vowel_set: str = VOWEL_SET,
    head: str = HEAD,
    device: str = DEVICE,
    label_policy: str = LABEL_POLICY,
    frames: str = "all",
) -> tuple[list[dict], dict | None]:
    """Same fold structure as evaluate.run_loso / confidence.collect_loso_frames, fixed to
    label_policy="nucleus" (training labels only -- evaluation protocol/denominator is governed
    by `frames`, see module docstring).

    Returns (recordings, silence_stats):
      recordings: one dict per TEST RECORDING (so sustained-run analysis can stay within a
        recording and never join across recordings), each holding its EVALUATED frames (all
        frames if frames=="all"; only "nucleus"-classified frames if frames=="nucleus") IN TIME
        ORDER: {"speaker": str, "true": str, "frames": [ {conf, margin, pred, runner_up}, ... ]}
      silence_stats: None when frames=="all". When frames=="nucleus", a dict
        {"n_silence_frames": int, "n_silence_pred_sil": int} tallied over every frame classified
        "silence" (within the vowel recordings that were otherwise restricted to their nucleus
        frames) -- i.e. exactly the frames excluded from the metric, kept here only to answer "did
        the model correctly say sil there" (item 5; informational, never mixed into the gating
        metric itself).
    """
    if frames not in ("all", "nucleus"):
        raise ValueError(f"unknown frames mode: {frames!r}")

    speaker_feats = build_all_speaker_features(data_dir)
    if device == "ufo":
        speaker_feats = {
            sid: s
            for sid, s in speaker_feats.items()
            if dataset.is_ufo_device(s.tokens_feats[0][0].device_label)
        }
    labels = dataset.vowel_set_labels(vowel_set)

    recordings = []
    silence_stats = {"n_silence_frames": 0, "n_silence_pred_sil": 0} if frames == "nucleus" else None

    for held_out_id, held_out in speaker_feats.items():
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        X_all, y_all = [], []
        X_gender, y_gender = [], []
        for s in train_speakers:
            X, y = s.stacked(vowel_set, include_calibration=True, label_policy=label_policy)
            if X.shape[0] == 0:
                continue
            X_all.append(X)
            y_all.append(y)
            if head == "gender" and s.gender == held_out.gender:
                X_gender.append(X)
                y_gender.append(y)

        model = VowelModel(vowel_set=vowel_set, feature_dim=X_all[0].shape[1])
        model.fit_head("all", np.concatenate(X_all), np.concatenate(y_all))
        if head == "gender" and X_gender and len(set(np.concatenate(y_gender).tolist())) >= 2:
            model.fit_head(held_out.gender, np.concatenate(X_gender), np.concatenate(y_gender))

        for idx, (tok, _feat) in enumerate(held_out.tokens_feats):
            if tok.is_calibration or tok.label not in labels:
                continue
            if frames == "nucleus" and tok.is_silence:
                continue

            wav = load_wav_mono(tok.wav_path)
            gender_arg = held_out.gender if head == "gender" else None
            results = batch_proba(wav, model, held_out.ref_rms, gender=gender_arg)
            if not results:
                continue

            if frames == "nucleus":
                frame_cls = held_out.frame_classes[idx]
                if len(frame_cls) != len(results):
                    raise RuntimeError(
                        f"frame_classes/results length mismatch for {held_out_id}/{tok.wav_path}: "
                        f"{len(frame_cls)} vs {len(results)}"
                    )
                silence_idx = np.nonzero(frame_cls == "silence")[0]
                if silence_idx.size:
                    silence_stats["n_silence_frames"] += int(silence_idx.size)
                    silence_stats["n_silence_pred_sil"] += sum(
                        1 for i in silence_idx if results[i]["vowel"] == config.SILENCE_LABEL
                    )
                keep_idx = np.nonzero(frame_cls == "nucleus")[0]
                if keep_idx.size == 0:
                    continue
                selected_results = [results[i] for i in keep_idx]
            else:
                selected_results = results

            rec_frames = [
                {
                    "conf": r["stable_conf"],
                    "margin": r["margin"],
                    "pred": r["vowel"],
                    "runner_up": r["runner_up"],
                }
                for r in selected_results
            ]
            recordings.append({"speaker": held_out_id, "true": tok.label, "frames": rec_frames})

    return recordings, silence_stats


class FrameArrays:
    """Flattened view of every evaluated frame across every test recording, plus an index back
    to which recording each frame belongs to (needed for the sustained-run measure)."""

    def __init__(self, recordings: list[dict]):
        conf, margin, pred, runner_up, true, rec_idx = [], [], [], [], [], []
        for ri, rec in enumerate(recordings):
            for f in rec["frames"]:
                conf.append(f["conf"])
                margin.append(f["margin"])
                pred.append(f["pred"])
                runner_up.append(f["runner_up"])
                true.append(rec["true"])
                rec_idx.append(ri)

        self.conf = np.array(conf, dtype=np.float64)
        self.margin = np.array(margin, dtype=np.float64)
        self.pred = np.array(pred, dtype=object)
        self.runner_up = np.array(runner_up, dtype=object)
        self.true = np.array(true, dtype=object)
        self.rec_idx = np.array(rec_idx, dtype=np.int64)
        self.correct = self.pred == self.true
        self.n_total = len(conf)
        self.is_pair = np.array(
            [frozenset((p, r)) in CONFUSABLE_PAIRS for p, r in zip(self.pred, self.runner_up)],
            dtype=bool,
        )
        self.recordings = recordings


# -- rule commit masks ------------------------------------------------------------------------------


def commit_global_conf(fa: FrameArrays, t: float) -> np.ndarray:
    return fa.conf >= t


def commit_global_margin(fa: FrameArrays, t: float) -> np.ndarray:
    return fa.margin >= t


def commit_pair_aware(fa: FrameArrays, m_pair: float, m_other: float) -> np.ndarray:
    return np.where(fa.is_pair, fa.margin >= m_pair, fa.margin >= m_other)


# -- metrics ------------------------------------------------------------------------------


def rule_metrics(fa: FrameArrays, commit_mask: np.ndarray) -> dict:
    n_total = fa.n_total
    n_committed = int(commit_mask.sum())
    confident_error_mask = commit_mask & ~fa.correct
    n_confident_errors = int(confident_error_mask.sum())
    return {
        "n_total": n_total,
        "n_committed": n_committed,
        "coverage": n_committed / n_total if n_total else None,
        "n_confident_errors": n_confident_errors,
        "confident_error_rate": n_confident_errors / n_total if n_total else None,
        "precision_committed": (
            (n_committed - n_confident_errors) / n_committed if n_committed else None
        ),
    }


def errors_by_pair(fa: FrameArrays, commit_mask: np.ndarray) -> dict:
    """Breakdown of remaining confident errors (true -> pred) restricted to the 4 confusable
    pairs tracked, plus an 'other' bucket for confident errors outside those pairs."""
    confident_error_mask = commit_mask & ~fa.correct
    counts: dict[str, int] = {}
    other = 0
    idx = np.nonzero(confident_error_mask)[0]
    for i in idx:
        true, pred = fa.true[i], fa.pred[i]
        key_pair = frozenset((true, pred))
        if key_pair in CONFUSABLE_PAIRS:
            key = f"{true}->{pred}"
            counts[key] = counts.get(key, 0) + 1
        else:
            other += 1
    counts["other_(non-tracked-pair)"] = other
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def pair_error_share_breakdown(fa: FrameArrays, commit_mask: np.ndarray) -> dict:
    """For item 1/4: among confident errors under `commit_mask`, the count/share (of ALL
    confident errors) belonging to each of the 4 tracked unordered confusable pairs individually,
    and combined."""
    err_mask = commit_mask & ~fa.correct
    n_err = int(err_mask.sum())
    by_pair_counts: dict[str, int] = {}
    for p in sorted(CONFUSABLE_PAIRS, key=lambda s: sorted(s)):
        a, b = sorted(p)
        key = f"{a}-{b}"
        cnt = int(
            np.sum(
                err_mask
                & (((fa.true == a) & (fa.pred == b)) | ((fa.true == b) & (fa.pred == a)))
            )
        )
        by_pair_counts[key] = cnt
    combined = sum(by_pair_counts.values())
    return {
        "n_errors": n_err,
        "by_pair_counts": by_pair_counts,
        "by_pair_share_of_all_errors": {
            k: (v / n_err if n_err else None) for k, v in by_pair_counts.items()
        },
        "combined_4pair_count": combined,
        "combined_4pair_share_of_all_errors": (combined / n_err if n_err else None),
    }


def pair_merge_accuracy(fa: FrameArrays, merge_pairs: list[tuple[str, str]]) -> dict:
    """Accuracy (no gating -- every frame committed) if each listed pair of vowels shares one
    visual state, i.e. a frame counts as correct if pred==true OR {true,pred} is one of the
    listed pairs."""
    merged_correct = fa.correct.copy()
    for a, b in merge_pairs:
        merged_correct |= ((fa.true == a) & (fa.pred == b)) | ((fa.true == b) & (fa.pred == a))
    n_correct = int(merged_correct.sum())
    return {
        "merged_pairs": [sorted((a, b)) for a, b in merge_pairs],
        "n_total": fa.n_total,
        "n_correct_or_merged": n_correct,
        "accuracy": n_correct / fa.n_total if fa.n_total else None,
    }


def sustained_error_fraction(fa: FrameArrays, commit_mask: np.ndarray, min_run: int = SUSTAINED_RUN_MIN) -> dict:
    """Fraction of ALL frames that belong to a run of >=min_run consecutive frames, WITHIN ONE
    recording, that are all committed, all wrong, and all predict the SAME wrong vowel. Runs
    never cross a recording boundary (each recording's frame sequence is treated independently,
    per the task's instruction)."""
    n_total = fa.n_total
    n_sustained = 0
    n_runs = 0
    by_recording_hit = 0  # recordings containing at least one sustained run

    for rec_i, rec in enumerate(fa.recordings):
        sel = np.nonzero(fa.rec_idx == rec_i)[0]
        if sel.size == 0:
            continue
        committed = commit_mask[sel]
        pred = fa.pred[sel]
        true = rec["true"]  # constant across this recording's frames
        wrong_committed = committed & (pred != true)

        run_len = 0
        run_pred = None
        hit_this_rec = False

        def _flush():
            nonlocal n_sustained, n_runs, hit_this_rec
            if run_len >= min_run:
                n_sustained += run_len
                n_runs += 1
                hit_this_rec = True

        for j in range(len(sel)):
            if wrong_committed[j] and pred[j] == run_pred:
                run_len += 1
            elif wrong_committed[j]:
                _flush()
                run_pred = pred[j]
                run_len = 1
            else:
                _flush()
                run_pred = None
                run_len = 0
        _flush()
        if hit_this_rec:
            by_recording_hit += 1

    return {
        "n_total": n_total,
        "n_frames_in_sustained_runs": n_sustained,
        "sustained_error_fraction": n_sustained / n_total if n_total else None,
        "n_sustained_runs": n_runs,
        "n_recordings_with_sustained_run": by_recording_hit,
        "n_recordings": len(fa.recordings),
        "min_run_frames": min_run,
    }


# -- sweeps ------------------------------------------------------------------------------


def sweep_global_conf(fa: FrameArrays, thresholds=CONF_THRESHOLDS) -> list[dict]:
    rows = []
    for t in thresholds:
        mask = commit_global_conf(fa, t)
        row = {"rule": "global_conf", "threshold": t}
        row.update(rule_metrics(fa, mask))
        rows.append(row)
    return rows


def sweep_global_margin(fa: FrameArrays, thresholds=MARGIN_THRESHOLDS) -> list[dict]:
    rows = []
    for t in thresholds:
        mask = commit_global_margin(fa, t)
        row = {"rule": "global_margin", "threshold": t}
        row.update(rule_metrics(fa, mask))
        rows.append(row)
    return rows


def sweep_pair_aware(fa: FrameArrays, m_pair_grid=M_PAIR_GRID, m_other_grid=M_OTHER_GRID) -> list[dict]:
    rows = []
    for m_other in m_other_grid:
        for m_pair in m_pair_grid:
            mask = commit_pair_aware(fa, m_pair, m_other)
            row = {"rule": "pair_aware", "m_pair": m_pair, "m_other": m_other}
            row.update(rule_metrics(fa, mask))
            rows.append(row)
    return rows


def _nearest(rows: list[dict], target_coverage: float) -> dict:
    valid = [r for r in rows if r["coverage"] is not None]
    return min(valid, key=lambda r: abs(r["coverage"] - target_coverage))


def _cov_range(rows: list[dict]) -> dict | None:
    covs = [r["coverage"] for r in rows if r["coverage"] is not None]
    return {"min_coverage": min(covs), "max_coverage": max(covs)} if covs else None


# -- top-level report ------------------------------------------------------------------------------


def run(data_dir: str, frames: str = "all") -> dict:
    recordings, silence_stats = collect_loso_records(data_dir, frames=frames)
    fa = FrameArrays(recordings)

    sweep_conf = sweep_global_conf(fa)
    sweep_margin = sweep_global_margin(fa)
    sweep_pair = sweep_pair_aware(fa)
    sweep_pair_primary = [r for r in sweep_pair if r["m_other"] == 0.1]  # the sweep the task
    # calls out explicitly: m_pair swept 0.1..0.6 with m_other fixed at 0.1

    matched_targets = (
        MATCHED_COVERAGE_TARGETS_NUCLEUS if frames == "nucleus" else MATCHED_COVERAGE_TARGETS_ALL
    )

    # matched-coverage comparison (nearest sweep point per rule per target). coverage_gap flags
    # how far the nearest achievable point actually is from the target -- large gaps mean the
    # comparison at that target is not apples-to-apples (see notes below).
    matched = []
    for target in matched_targets:
        row = {"target_coverage": target}
        for rule_name, rows in (
            ("global_conf", sweep_conf),
            ("global_margin", sweep_margin),
            ("pair_aware", sweep_pair_primary),
        ):
            r = dict(_nearest(rows, target))
            r["coverage_gap"] = (
                abs(r["coverage"] - target) if r["coverage"] is not None else None
            )
            row[rule_name] = r
        matched.append(row)

    # Sweep-range coverage limits: the min/max coverage each rule's SPECIFIED sweep range can
    # actually reach. If a rule's min achievable coverage is well above a matched_coverage
    # target, that row's "nearest point" is not a real match -- flagged explicitly in `notes`.
    sweep_coverage_ranges = {
        "global_conf": _cov_range(sweep_conf),
        "global_margin": _cov_range(sweep_margin),
        "pair_aware_primary_m_other_0.1": _cov_range(sweep_pair_primary),
        "pair_aware_full_grid": _cov_range(sweep_pair),
    }

    notes = [
        f"global_conf's swept range (0.30..0.95) reaches coverage "
        f"{sweep_coverage_ranges['global_conf']['min_coverage']:.4f}.."
        f"{sweep_coverage_ranges['global_conf']['max_coverage']:.4f}.",
        f"global_margin's swept range (0.00..0.60) reaches coverage "
        f"{sweep_coverage_ranges['global_margin']['min_coverage']:.4f}.."
        f"{sweep_coverage_ranges['global_margin']['max_coverage']:.4f}.",
        f"pair_aware's primary sweep (m_pair 0.1..0.6, m_other=0.1) reaches coverage "
        f"{sweep_coverage_ranges['pair_aware_primary_m_other_0.1']['min_coverage']:.4f}.."
        f"{sweep_coverage_ranges['pair_aware_primary_m_other_0.1']['max_coverage']:.4f}; "
        f"the full grid (m_other in {{0,0.1,0.2}}) reaches "
        f"{sweep_coverage_ranges['pair_aware_full_grid']['min_coverage']:.4f}.."
        f"{sweep_coverage_ranges['pair_aware_full_grid']['max_coverage']:.4f}.",
        "Root cause when a target is unreachable: stable_conf and margin are both heavily "
        "right-skewed (LDA softmax posteriors tend to be extreme), so even fairly strict "
        "margin/pair thresholds within the swept ranges exclude only a minority of frames.",
    ]
    for row in matched:
        tgt = row["target_coverage"]
        for rule_name in ("global_conf", "global_margin", "pair_aware"):
            r = row[rule_name]
            gap = r["coverage_gap"]
            if gap is not None and gap > 0.05:
                notes.append(
                    f"NOT a real match: at target {tgt:.0%} coverage, {rule_name}'s nearest "
                    f"achievable sweep point only reaches {r['coverage']:.4f} coverage "
                    f"(gap {gap:.4f} > 5pp)."
                )

    # best pair-aware operating point near 70% coverage: search the FULL grid (all m_other),
    # pick lowest confident_error_rate among points within 5pp of 70% coverage; fall back to
    # nearest-coverage point if none land in that band.
    near_70 = [r for r in sweep_pair if r["coverage"] is not None and abs(r["coverage"] - 0.70) <= 0.05]
    if near_70:
        best_pair_70 = min(near_70, key=lambda r: r["confident_error_rate"])
    else:
        best_pair_70 = _nearest(sweep_pair, 0.70)
    best_pair_mask = commit_pair_aware(fa, best_pair_70["m_pair"], best_pair_70["m_other"])
    best_pair_error_breakdown = errors_by_pair(fa, best_pair_mask)
    best_pair_sustained = sustained_error_fraction(fa, best_pair_mask)

    # sustained-error measure per rule, each at its own nearest-to-target-coverage operating
    # point. "all"-frames mode keeps the original single 70% target; "nucleus"-frames mode adds
    # 90% per the task.
    sustained_targets = (
        SUSTAINED_COVERAGE_TARGETS_NUCLEUS if frames == "nucleus" else SUSTAINED_COVERAGE_TARGETS_ALL
    )
    sustained_by_target: dict[str, dict] = {}
    for target in sustained_targets:
        conf_op = _nearest(sweep_conf, target)
        margin_op = _nearest(sweep_margin, target)
        pair_op = _nearest(sweep_pair_primary, target)

        sustained_conf = sustained_error_fraction(fa, commit_global_conf(fa, conf_op["threshold"]))
        sustained_margin = sustained_error_fraction(fa, commit_global_margin(fa, margin_op["threshold"]))
        sustained_pair = sustained_error_fraction(
            fa, commit_pair_aware(fa, pair_op["m_pair"], pair_op["m_other"])
        )

        entry = {
            "global_conf": {"operating_point": conf_op, "sustained": sustained_conf},
            "global_margin": {"operating_point": margin_op, "sustained": sustained_margin},
            "pair_aware_primary": {"operating_point": pair_op, "sustained": sustained_pair},
        }
        # sanity check: sustained_error_fraction must never exceed confident_error_rate at the
        # same operating point (a prior indexing bug violated this).
        for rule_name, e in entry.items():
            op, sus = e["operating_point"], e["sustained"]
            cer = op["confident_error_rate"]
            sef = sus["sustained_error_fraction"]
            e["sanity_sustained_le_confident_error"] = (
                bool(sef <= cer) if (cer is not None and sef is not None) else None
            )
        sustained_by_target[f"near_{int(round(target * 100))}pct_coverage"] = entry

    report = {
        "vowel_set": VOWEL_SET,
        "head": HEAD,
        "device": DEVICE,
        "label_policy": LABEL_POLICY,
        "frames_mode": frames,
        "confusable_pairs": [sorted(p) for p in CONFUSABLE_PAIRS],
        "n_speakers": len({r["speaker"] for r in recordings}),
        "n_recordings": len(recordings),
        "n_frames": fa.n_total,
        "generated_at": datetime.now(timezone.utc).isoformat(),

        "sweep_global_conf": sweep_conf,
        "sweep_global_margin": sweep_margin,
        "sweep_pair_aware_full_grid": sweep_pair,
        "sweep_pair_aware_primary_m_other_0.1": sweep_pair_primary,

        "sweep_coverage_ranges": sweep_coverage_ranges,
        "notes": notes,
        "matched_coverage_comparison": matched,

        "best_pair_aware_near_70pct_coverage": {
            "operating_point": best_pair_70,
            "errors_by_pair": best_pair_error_breakdown,
            "sustained": best_pair_sustained,
        },

        "sustained_error_by_target_coverage": sustained_by_target,
    }

    if frames == "nucleus":
        all_committed = np.ones(fa.n_total, dtype=bool)
        baseline_metrics = rule_metrics(fa, all_committed)
        report["baseline_no_gating"] = {
            "accuracy": baseline_metrics["precision_committed"],  # coverage=1 so this *is* accuracy
            "metrics": baseline_metrics,
            "errors_by_pair": errors_by_pair(fa, all_committed),
            "pair_error_share_breakdown": pair_error_share_breakdown(fa, all_committed),
        }
        report["pair_merge_bounds_no_gating"] = [
            {"label": label, **pair_merge_accuracy(fa, pairs)}
            for label, pairs in PAIR_MERGE_CONFIGS
        ]
        report["silence_frame_prediction"] = {
            "note": (
                "Informational only -- NOT part of the confident-error/coverage metric. Measures, "
                "on the 'silence'-classified frames EXCLUDED from the nucleus-frames denominator, "
                "what fraction the model predicts 'sil' on."
            ),
            "n_silence_frames": silence_stats["n_silence_frames"],
            "n_silence_pred_sil": silence_stats["n_silence_pred_sil"],
            "fraction_predicted_sil": (
                silence_stats["n_silence_pred_sil"] / silence_stats["n_silence_frames"]
                if silence_stats["n_silence_frames"]
                else None
            ),
        }

    return report


# -- printing ------------------------------------------------------------------------------


def _pct(x):
    return "-" if x is None else f"{x * 100:.2f}%"


def print_summary(report: dict) -> None:
    print(f"\n=== gating report: vowel_set={report['vowel_set']} head={report['head']} "
          f"device={report['device']} label_policy={report['label_policy']} "
          f"frames={report['frames_mode']} ===")
    print(f"n_speakers={report['n_speakers']} n_recordings={report['n_recordings']} n_frames={report['n_frames']}")
    print(f"confusable pairs tracked: {report['confusable_pairs']}")

    if "baseline_no_gating" in report:
        base = report["baseline_no_gating"]
        print(f"\n-- baseline (no gating) over {report['frames_mode']} frames --")
        print(f"accuracy={_pct(base['accuracy'])}")
        print(f"pair_error_share_breakdown: {base['pair_error_share_breakdown']}")

    if "pair_merge_bounds_no_gating" in report:
        print("\n-- pair-merge bounds (no gating) --")
        for row in report["pair_merge_bounds_no_gating"]:
            print(f"   {row['label']:<28} accuracy={_pct(row['accuracy'])}")

    if "silence_frame_prediction" in report:
        sfp = report["silence_frame_prediction"]
        print("\n-- silence-frame prediction (informational, excluded from metric) --")
        print(
            f"n_silence_frames={sfp['n_silence_frames']} "
            f"n_pred_sil={sfp['n_silence_pred_sil']} "
            f"fraction_predicted_sil={_pct(sfp['fraction_predicted_sil'])}"
        )

    print("\n-- NOTES (apples-to-apples caveats) --")
    for n in report["notes"]:
        print(f"* {n}")

    print("\n-- matched-coverage comparison (nearest sweep point to each target; see note field) --")
    header = (f"{'target':>7} | {'rule':>13} {'point':>22} {'coverage':>9} {'gap':>7} "
               f"{'conf_err_rate':>14} {'precision':>10}")
    print(header)
    for row in report["matched_coverage_comparison"]:
        tgt = row["target_coverage"]
        for rule_name in ("global_conf", "global_margin", "pair_aware"):
            r = row[rule_name]
            if rule_name == "pair_aware":
                point = f"m_pair={r['m_pair']},m_other={r['m_other']}"
            else:
                point = f"t={r['threshold']}"
            flag = " *" if r["coverage_gap"] is not None and r["coverage_gap"] > 0.05 else ""
            print(
                f"{tgt:>7.0%} | {rule_name:>13} {point:>22} {_pct(r['coverage']):>9} "
                f"{_pct(r['coverage_gap']):>7} {_pct(r['confident_error_rate']):>14} "
                f"{_pct(r['precision_committed']):>10}{flag}"
            )
        print()

    best = report["best_pair_aware_near_70pct_coverage"]
    op = best["operating_point"]
    print("-- best pair-aware operating point near 70% coverage --")
    print(f"m_pair={op['m_pair']} m_other={op['m_other']} coverage={_pct(op['coverage'])} "
          f"confident_error_rate={_pct(op['confident_error_rate'])} precision={_pct(op['precision_committed'])}")
    print("errors_by_pair:")
    for k, v in best["errors_by_pair"].items():
        print(f"   {k:>28} {v}")
    sus = best["sustained"]
    print(f"sustained (>=10-frame same-wrong-vowel runs): fraction={_pct(sus['sustained_error_fraction'])} "
          f"n_runs={sus['n_sustained_runs']} recordings_hit={sus['n_recordings_with_sustained_run']}/{sus['n_recordings']}")

    print("\n-- sustained-error measure per rule at (each rule's own) nearest-to-target-coverage point --")
    for target_key, entry in report["sustained_error_by_target_coverage"].items():
        print(f" [{target_key}]")
        for rule_name, e in entry.items():
            if rule_name == "sanity_sustained_le_confident_error":
                continue
            op = e["operating_point"]
            sus = e["sustained"]
            pt = (f"t={op['threshold']}" if "threshold" in op else f"m_pair={op['m_pair']},m_other={op['m_other']}")
            print(
                f"   {rule_name:>16}  point={pt:>22}  coverage={_pct(op['coverage'])}  "
                f"conf_err_rate={_pct(op['confident_error_rate'])}  sustained_frac={_pct(sus['sustained_error_fraction'])}  "
                f"n_runs={sus['n_sustained_runs']}  sane={e.get('sanity_sustained_le_confident_error')}"
            )
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--frames",
        choices=["all", "nucleus"],
        default="all",
        help="'all' (default): score every frame of every evaluated recording, including lead-in/"
             "lead-out silence (original convention). 'nucleus': restrict scoring to each test "
             "recording's own nucleus.classify_frames()=='nucleus' frames, dropping silence/"
             "transition frames and silence recordings entirely (corrected denominator for the "
             "confident-error/coverage gating metric).",
    )
    args = ap.parse_args()

    report = run(args.data, frames=args.frames)

    out = Path(args.out) if args.out else None
    if out is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"gating_nucleusframes_{ts}.json" if args.frames == "nucleus" else f"gating_{ts}.json"
        out = Path("reports") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print_summary(report)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
