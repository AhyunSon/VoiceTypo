"""python -m recognizer.gating_pretrained --data ../voice_collector/data [--skip-task2] [--limit-speakers N]

TASK 1 (primary): confident-error/coverage gating curve for the CURRENT BEST deployable
configuration -- frozen wav2vec2-large-xlsr-korean layer 12, strictly causal 800ms window
(L=0, per_window normalization -- streaming_pretrained.py's "L0_normi" condition), per-fold
gender-head LDA, label_policy="nucleus", vowel_set="v7", PLUS the o/u specialist MLP routed
on the main model's top-1 being "o" or "u" (ou_specialist.py's "mlp__ruleA_top1" variant).
Reference numbers (seed=0, ou_specialist.py's own 233,108-frame convention):
0.8765 utterance accuracy, 83.08% nucleus-frame accuracy, o-u errors 9037/233108.

TASK 2 (secondary): re-fit just the o/u MLP specialist with random_state in {1,2} (full
32-fold LOSO each, same main model and same held-out frames as seed 0) to check whether the
seed-0 gain is seed-robust.

This module re-runs the 32-fold LOSO loop itself (never imported from ou_specialist.py's own
run_experiment/Accumulator, which tracks only pred/true -- not the confidence/margin/
runner-up/per-recording-ordered records gating.py's sweep machinery needs), but reuses,
UNMODIFIED: ou_specialist.load_cached_speaker_features (CPU-only read of the .npz cache
streaming_pretrained.py already produced -- this module never touches the encoder or the
GPU), ou_specialist.collect_fold_training_data / fit_main_model / OU_CLASSES / MLP_PARAMS,
pretrained.pretrained_frame_predictions (same causal 200ms stable_conf smoothing the rest of
the project uses), streaming.utterance_vote, and gating.py's FrameArrays / rule_metrics /
sustained_error_fraction / pair_error_share_breakdown / CONF_THRESHOLDS / SUSTAINED_RUN_MIN --
the SAME code that produced the old MFCC gating numbers (10.4%/21.3% sustained-error at
~70%/90% coverage), so this run's numbers compare directly.

-- DENOMINATOR (task-flagged 233,108 vs 226,053 discrepancy) --
Task 1's gating curve uses gating.py's "nucleus" convention: only nucleus.classify_frames()
=="nucleus" frames of the 640 non-calibration VOWEL recordings (tok.is_silence recordings
excluded entirely) -- 226,053 frames, NOT the pretrained-path convention of 233,108 (which
also counts the 32 silence recordings' own "nucleus"-classified frames). This is deliberate:
the old MFCC sustained-error numbers (10.4%/21.3%) this task compares against were measured
under gating.py's 226,053 convention, and "does the installation show a confident WRONG
vowel while the visitor is actually voicing one" has nothing to do with the 32 silence
recordings. n_frames is stated explicitly in the output JSON.

Task 2's seed-check instead reproduces ou_specialist.py's OWN convention exactly (silence
recordings included, 233,108 frames, 672 utterances) so its seed-0 numbers are checked
against the established 0.8765/83.08%/9037 reference bit-for-bit (modulo sklearn's own
run-to-run float nondeterminism, if any, at a fixed random_state).

-- SPECIALIST-VS-MAIN CONFIDENCE SCALE --
The main model's per-frame decision AND its stable_conf are both already derived from the
SAME 200ms causal-smoothed posterior (pretrained.pretrained_frame_predictions does this).
The o/u specialist's ROUTING DECISION is, by ou_specialist.py's own definition (the one that
produces the 0.8765/83.08%/9037 reference), the specialist's RAW per-frame .predict() --
UNSMOOTHED. To keep that same decision function (so this module's coverage=1 baseline
matches the established reference), the FINAL PREDICTED CLASS at a routed frame stays the
specialist's raw unsmoothed prediction here too. For CONFIDENCE, this module separately
computes the specialist's own 2-class predict_proba() over EVERY frame of the recording
(temporal order preserved, so the moving average's time axis stays continuous), applies the
IDENTICAL causal_moving_average(window=STABLE_FRAMES) the main model uses, and reads off the
smoothed probability of whichever class ended up being the final (unsmoothed) prediction.
This makes the confidence number comparable IN FORM to the main model's stable_conf (both
are 200ms causal-smoothed posteriors of the committed class) even though the underlying
classifiers differ -- stated here plainly rather than silently mixed. margin/runner_up at
routed frames come from that same smoothed 2-class specialist posterior (runner_up is simply
"the other of {o,u}").
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, dataset, features, gating
from .ou_specialist import (
    CACHE_ROOT,
    HEAD,
    LABEL_POLICY,
    MLP_PARAMS,
    OU_CLASSES,
    VOWEL_SET,
    collect_fold_training_data,
    fit_main_model,
    load_cached_speaker_features,
)
from .pretrained import pretrained_frame_predictions
from .streaming import utterance_vote
from .streaming_pretrained import FEAT_KEY

CONF_THRESHOLDS = gating.CONF_THRESHOLDS  # 0.30..0.95 step 0.05, 14 points (task's exact sweep)
SUSTAINED_RUN_MIN = gating.SUSTAINED_RUN_MIN  # 10 frames == 100ms @ 10ms hop
MATCHED_COVERAGE_TARGETS = [0.70, 0.90]
CALIBRATION_BIN_EDGES = [round(0.1 * i, 1) for i in range(11)]  # 0.0..1.0 step 0.1

PRIMARY_SEED = 0
SEED_CHECK_SEEDS = (1, 2)

OLD_MFCC_SUSTAINED_REFERENCE = {
    "near_70pct": {"coverage": 0.70, "sustained_error_fraction": 0.104},
    "near_90pct": {"coverage": 0.90, "sustained_error_fraction": 0.213},
    "note": "recognizer/gating.py MFCC run (nucleus-frame convention), mean confidence 0.967 "
            "vs actual accuracy 0.879 (overconfident in every bin) -- see project history.",
}


# -- specialist fitting -----------------------------------------------------------------------


def fit_mlp_specialist(ou_by_speaker, random_state: int):
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    X_ou = np.concatenate([x for _, x, _ in ou_by_speaker])
    y_ou = np.concatenate([y for _, _, y in ou_by_speaker])
    scaler = StandardScaler().fit(X_ou)
    params = dict(MLP_PARAMS)
    params["random_state"] = random_state
    mlp = MLPClassifier(**params)
    mlp.fit(scaler.transform(X_ou), y_ou)
    return mlp, scaler


def _smoothed_specialist_probs(X_layer: np.ndarray, mlp, scaler) -> tuple[np.ndarray, list[str]]:
    """(T, 2) causally-smoothed specialist posterior over the WHOLE token (not just routed
    frames) -- smoothing over the full token keeps the moving average's time axis continuous,
    exactly how the main model's stable_conf is computed."""
    raw = mlp.predict_proba(scaler.transform(X_layer))
    smoothed = features.causal_moving_average(raw, window=config.STABLE_FRAMES)
    return smoothed, list(mlp.classes_)


# -- per-token evaluation ---------------------------------------------------------------------


def evaluate_token_gating(tok, feat_by_layer, frame_cls, gender, model_obj, mlp, scaler):
    """Task-1 record for ONE vowel (non-silence, non-calibration) recording: main-model
    predictions with the o/u specialist routed in (ruleA_top1), restricted to this
    recording's nucleus-classified frames, in time order. Returns None if there are no
    nucleus frames (never happens for the 640 vowel recordings, see nucleus.py's own
    fallback guard, but checked defensively)."""
    X_layer = feat_by_layer[FEAT_KEY]
    results = pretrained_frame_predictions(X_layer, model_obj, gender)
    if not results:
        return None
    if len(frame_cls) != len(results):
        raise RuntimeError(
            f"frame_classes/results length mismatch for {tok.wav_path}: "
            f"{len(frame_cls)} vs {len(results)}"
        )
    nuc_mask = frame_cls == "nucleus"
    if not np.any(nuc_mask):
        return None

    main_pred = np.array([r["vowel"] for r in results], dtype=object)
    main_conf = np.array([r["stable_conf"] for r in results], dtype=np.float64)
    main_margin = np.array([r["margin"] for r in results], dtype=np.float64)
    main_runner = np.array([r["runner_up"] for r in results], dtype=object)

    route_mask = np.isin(main_pred, OU_CLASSES)  # ruleA_top1, over ALL frames (matches ou_specialist.py)

    final_pred = main_pred.copy()
    final_conf = main_conf.copy()
    final_margin = main_margin.copy()
    final_runner = main_runner.copy()

    if np.any(route_mask):
        spec_smoothed, classes_order = _smoothed_specialist_probs(X_layer, mlp, scaler)
        oidx, uidx = classes_order.index("o"), classes_order.index("u")
        spec_raw_pred = mlp.predict(scaler.transform(X_layer[route_mask]))  # unsmoothed decision, matches reference
        final_pred[route_mask] = spec_raw_pred

        is_o = final_pred == "o"
        is_u = final_pred == "u"
        po, pu = spec_smoothed[:, oidx], spec_smoothed[:, uidx]
        chosen_conf = np.where(is_o, po, np.where(is_u, pu, main_conf))
        other_conf = np.where(is_o, pu, np.where(is_u, po, main_conf))
        final_conf = np.where(route_mask, chosen_conf, main_conf)
        final_margin = np.where(route_mask, chosen_conf - other_conf, main_margin)
        final_runner = np.where(route_mask, np.where(is_o, "u", "o"), main_runner)

    idx_keep = np.nonzero(nuc_mask)[0]
    rec_frames = [
        {
            "conf": float(final_conf[i]),
            "margin": float(final_margin[i]),
            "pred": final_pred[i],
            "runner_up": final_runner[i],
        }
        for i in idx_keep
    ]
    return {"speaker": tok.speaker_id, "true": tok.label, "frames": rec_frames}


def evaluate_fold_for_gating(held_out, model_obj, mlp, scaler, labels, recordings_out: list) -> None:
    for idx, (tok, feat_by_layer) in enumerate(held_out.tokens_feats):
        if tok.is_calibration or tok.label not in labels or tok.is_silence:
            continue
        rec = evaluate_token_gating(
            tok, feat_by_layer, held_out.frame_classes[idx], held_out.gender, model_obj, mlp, scaler
        )
        if rec is not None:
            recordings_out.append(rec)


def evaluate_fold_seedcheck(held_out, model_obj, mlp, scaler, labels, acc_stats: dict) -> None:
    """Mirrors ou_specialist.py's own Accumulator/evaluate_fold convention EXACTLY (silence
    recordings included, utterance vote over ALL frames, nucleus-frame stats/ou-error-count
    restricted to nucleus.classify_frames()=="nucleus" frames) -- the 233,108-frame / 672-
    utterance convention, so seed-0 here is checked against the established reference."""
    for idx, (tok, feat_by_layer) in enumerate(held_out.tokens_feats):
        if tok.is_calibration or tok.label not in labels:
            continue
        X_layer = feat_by_layer[FEAT_KEY]
        results = pretrained_frame_predictions(X_layer, model_obj, held_out.gender)
        if not results:
            continue
        frame_cls = held_out.frame_classes[idx]
        if len(frame_cls) != len(results):
            raise RuntimeError(
                f"frame_classes/results length mismatch for {tok.wav_path}: "
                f"{len(frame_cls)} vs {len(results)}"
            )
        main_pred = np.array([r["vowel"] for r in results], dtype=object)
        route_mask = np.isin(main_pred, OU_CLASSES)
        final_pred = main_pred.copy()
        if np.any(route_mask):
            spec_pred = mlp.predict(scaler.transform(X_layer[route_mask]))
            final_pred[route_mask] = spec_pred

        vote = utterance_vote([{"vowel": p} for p in final_pred])
        acc_stats["utt_total"] += 1
        acc_stats["utt_correct"] += int(vote == tok.label)

        nuc_mask = frame_cls == "nucleus"
        if np.any(nuc_mask):
            nuc_pred = final_pred[nuc_mask]
            acc_stats["nuc_total"] += int(nuc_mask.sum())
            acc_stats["nuc_correct"] += int(np.sum(nuc_pred == tok.label))
            acc_stats["ou_errors"] += int(
                np.sum((nuc_pred == "o") & (tok.label == "u"))
                + np.sum((nuc_pred == "u") & (tok.label == "o"))
            )


# -- calibration table -------------------------------------------------------------------------


def calibration_table(fa: gating.FrameArrays, edges=CALIBRATION_BIN_EDGES) -> list[dict]:
    rows = []
    n_bins = len(edges) - 1
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (fa.conf >= lo) & (fa.conf <= hi)
            label = f"[{lo:.1f},{hi:.1f}]"
        else:
            mask = (fa.conf >= lo) & (fa.conf < hi)
            label = f"[{lo:.1f},{hi:.1f})"
        n = int(mask.sum())
        rows.append(
            {
                "bin": label,
                "n_frames": n,
                "mean_confidence": float(fa.conf[mask].mean()) if n else None,
                "observed_accuracy": float(fa.correct[mask].mean()) if n else None,
                "overconfident": (
                    bool(fa.conf[mask].mean() > fa.correct[mask].mean()) if n else None
                ),
            }
        )
    return rows


# -- top-level run -----------------------------------------------------------------------------


def run(
    data_dir: str,
    cache_root: Path,
    skip_task2: bool = False,
    limit_speakers: int | None = None,
) -> dict:
    print("[gating_pretrained] loading cached L0_normi features (CPU-only, no GPU/encoder touched)...")
    t0 = time.time()
    speaker_feats = load_cached_speaker_features(data_dir, cache_root=cache_root)
    speaker_ids = list(speaker_feats.keys())
    if limit_speakers is not None:
        speaker_ids = speaker_ids[:limit_speakers]
        print(f"[gating_pretrained] DEBUG: limited to {len(speaker_ids)} held-out speakers "
              f"(NOT a valid final result)")
    print(f"[gating_pretrained] loaded {len(speaker_feats)} speakers in {time.time()-t0:.1f}s "
          f"(evaluating {len(speaker_ids)} as held-out)")

    labels = dataset.vowel_set_labels(VOWEL_SET)

    recordings: list[dict] = []  # Task 1, seed 0, gating.py nucleus/vowel-only convention
    seeds_to_run = [PRIMARY_SEED] + ([] if skip_task2 else list(SEED_CHECK_SEEDS))
    seedcheck_stats = {
        s: {"utt_total": 0, "utt_correct": 0, "nuc_total": 0, "nuc_correct": 0, "ou_errors": 0}
        for s in seeds_to_run
    }

    t_start = time.time()
    for fold_i, held_out_id in enumerate(speaker_ids, start=1):
        t0 = time.time()
        held_out = speaker_feats[held_out_id]
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        X_all, y_all, X_gender, y_gender, ou_by_speaker = collect_fold_training_data(
            train_speakers, held_out.gender
        )
        model_obj = fit_main_model(X_all, y_all, X_gender, y_gender, held_out.gender)

        for s in seeds_to_run:
            mlp_s, scaler_s = fit_mlp_specialist(ou_by_speaker, random_state=s)
            evaluate_fold_seedcheck(held_out, model_obj, mlp_s, scaler_s, labels, seedcheck_stats[s])
            if s == PRIMARY_SEED:
                evaluate_fold_for_gating(held_out, model_obj, mlp_s, scaler_s, labels, recordings)

        dt = time.time() - t0
        print(
            f"[gating_pretrained] fold {fold_i}/{len(speaker_ids)} held_out={held_out_id} "
            f"({dt:.1f}s, elapsed {time.time()-t_start:.0f}s)"
        )

    total_s = time.time() - t_start

    # -- Task 1: gating sweep -------------------------------------------------------------------
    fa = gating.FrameArrays(recordings)
    n_speakers_eval = len({r["speaker"] for r in recordings})

    sweep = []
    for t in CONF_THRESHOLDS:
        mask = gating.commit_global_conf(fa, t)
        row = {"threshold": t}
        row.update(gating.rule_metrics(fa, mask))
        sus = gating.sustained_error_fraction(fa, mask, min_run=SUSTAINED_RUN_MIN)
        row["sustained_error_fraction"] = sus["sustained_error_fraction"]
        row["n_frames_in_sustained_runs"] = sus["n_frames_in_sustained_runs"]
        row["n_sustained_runs"] = sus["n_sustained_runs"]
        cer, sef = row["confident_error_rate"], sus["sustained_error_fraction"]
        row["sanity_sustained_le_confident_error"] = (
            bool(sef <= cer) if (cer is not None and sef is not None) else None
        )
        sweep.append(row)

    matched = {}
    for target in MATCHED_COVERAGE_TARGETS:
        r = gating._nearest(sweep, target)
        mask = gating.commit_global_conf(fa, r["threshold"])
        pair_share = gating.pair_error_share_breakdown(fa, mask)
        n_err = pair_share["n_errors"]
        other = n_err - pair_share["combined_4pair_count"]
        pair_share["other_count"] = other
        pair_share["other_share_of_all_errors"] = other / n_err if n_err else None
        sus = gating.sustained_error_fraction(fa, mask, min_run=SUSTAINED_RUN_MIN)
        matched[f"near_{int(round(target * 100))}pct"] = {
            "target_coverage": target,
            "operating_point": r,
            "coverage_gap": abs(r["coverage"] - target) if r["coverage"] is not None else None,
            "pair_breakdown": pair_share,
            "sustained": sus,
            "old_mfcc_sustained_error_fraction": OLD_MFCC_SUSTAINED_REFERENCE[f"near_{int(round(target*100))}pct"]["sustained_error_fraction"],
        }

    all_committed = np.ones(fa.n_total, dtype=bool)
    baseline_metrics = gating.rule_metrics(fa, all_committed)
    baseline_pair = gating.pair_error_share_breakdown(fa, all_committed)

    calib_table = calibration_table(fa)

    task1_report = {
        "frames_mode": "nucleus (gating.py convention: vowel recordings only, silence recordings excluded)",
        "n_speakers": n_speakers_eval,
        "n_recordings": len(recordings),
        "n_frames": fa.n_total,
        "confusable_pairs": [sorted(p) for p in gating.CONFUSABLE_PAIRS],
        "sweep_global_conf": sweep,
        "matched_coverage_comparison": matched,
        "old_mfcc_reference": OLD_MFCC_SUSTAINED_REFERENCE,
        "baseline_no_gating": {
            "metrics": baseline_metrics,
            "accuracy": baseline_metrics["precision_committed"],
            "pair_error_share_breakdown": baseline_pair,
        },
        "calibration_table": calib_table,
    }

    # -- Task 2: seed check ----------------------------------------------------------------------
    seed_report = None
    if not skip_task2:
        seed_report = {}
        for s in seeds_to_run:
            st = seedcheck_stats[s]
            seed_report[str(s)] = {
                "random_state": s,
                "utterance_accuracy": st["utt_correct"] / st["utt_total"] if st["utt_total"] else None,
                "nucleus_only_frame_accuracy": st["nuc_correct"] / st["nuc_total"] if st["nuc_total"] else None,
                "n_utterances": st["utt_total"],
                "n_nucleus_frames": st["nuc_total"],
                "ou_error_count": st["ou_errors"],
            }
        utt_accs = [seed_report[str(s)]["utterance_accuracy"] for s in seeds_to_run]
        nuc_accs = [seed_report[str(s)]["nucleus_only_frame_accuracy"] for s in seeds_to_run]
        ou_errs = [seed_report[str(s)]["ou_error_count"] for s in seeds_to_run]
        seed_report["_spread"] = {
            "utterance_accuracy": {"min": min(utt_accs), "max": max(utt_accs), "range": max(utt_accs) - min(utt_accs)},
            "nucleus_only_frame_accuracy": {"min": min(nuc_accs), "max": max(nuc_accs), "range": max(nuc_accs) - min(nuc_accs)},
            "ou_error_count": {"min": min(ou_errs), "max": max(ou_errs), "range": max(ou_errs) - min(ou_errs)},
        }
        seed_report["_note"] = (
            "Convention matches ou_specialist.py's own (silence recordings included, 233108 "
            "nucleus frames / 672 utterances) so seed-0 here is checked against that module's "
            "established reference (0.8765 utt_acc / 0.8308 nuc_acc / 9037 ou_errors)."
        )
    else:
        print("[gating_pretrained] Task 2 skipped per --skip-task2.")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "condition": {
            "model": "kresnik/wav2vec2-large-xlsr-korean", "layer": 12,
            "window": "L=0 causal 800ms, per_window norm (L0_normi)",
            "vowel_set": VOWEL_SET, "head": HEAD, "label_policy": LABEL_POLICY,
            "specialist": "mlp (ruleA_top1 routing on main top-1 in {o,u})",
        },
        "reference_deployable_config": {
            "utterance_accuracy": 0.8765, "nucleus_only_frame_accuracy": 0.8308,
            "ou_error_count": 9037, "n_nucleus_frames": 233108,
        },
        "task1_gating": task1_report,
        "task2_seed_check": seed_report,
        "n_speakers_total": len(speaker_feats),
        "n_speakers_evaluated": len(speaker_ids),
        "timings_s": {"total": total_s, "mean_per_fold": total_s / len(speaker_ids) if speaker_ids else None},
    }
    return report


# -- printing -----------------------------------------------------------------------------------


def _pct(x):
    return "-" if x is None else f"{x * 100:.2f}%"


def print_summary(report: dict) -> None:
    t1 = report["task1_gating"]
    print(f"\n=== gating_pretrained report ===")
    print(f"n_speakers={t1['n_speakers']} n_recordings={t1['n_recordings']} n_frames={t1['n_frames']}")
    print(f"baseline (no gating) accuracy={_pct(t1['baseline_no_gating']['accuracy'])}")

    print("\n-- sweep (threshold, coverage, confident_error_rate, precision, sustained_error_rate) --")
    for row in t1["sweep_global_conf"]:
        print(
            f"  t={row['threshold']:.2f}  coverage={_pct(row['coverage'])}  "
            f"conf_err_rate={_pct(row['confident_error_rate'])}  precision={_pct(row['precision_committed'])}  "
            f"sustained={_pct(row['sustained_error_fraction'])}  sane={row['sanity_sustained_le_confident_error']}"
        )

    print("\n-- matched coverage vs old MFCC --")
    for key, m in t1["matched_coverage_comparison"].items():
        op = m["operating_point"]
        print(
            f"  {key}: t={op['threshold']} coverage={_pct(op['coverage'])} "
            f"sustained={_pct(m['sustained']['sustained_error_fraction'])} "
            f"(old MFCC: {_pct(m['old_mfcc_sustained_error_fraction'])})"
        )
        print(f"     pair_breakdown: {m['pair_breakdown']['by_pair_counts']} other={m['pair_breakdown']['other_count']}")

    print("\n-- calibration table --")
    for row in t1["calibration_table"]:
        print(
            f"  {row['bin']:>12}  n={row['n_frames']:>7}  mean_conf={_pct(row['mean_confidence'])}  "
            f"obs_acc={_pct(row['observed_accuracy'])}  overconfident={row['overconfident']}"
        )

    t2 = report["task2_seed_check"]
    if t2:
        print("\n-- task 2: seed check --")
        for k, v in t2.items():
            if k.startswith("_"):
                continue
            print(
                f"  seed={v['random_state']}  utt_acc={_pct(v['utterance_accuracy'])}  "
                f"nuc_acc={_pct(v['nucleus_only_frame_accuracy'])}  ou_errors={v['ou_error_count']}"
            )
        print(f"  spread: {t2['_spread']}")
    else:
        print("\n-- task 2: SKIPPED --")

    print(f"\ntotal time: {report['timings_s']['total']:.0f}s "
          f"({report['timings_s']['mean_per_fold']:.1f}s/fold)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    ap.add_argument("--skip-task2", action="store_true")
    ap.add_argument("--limit-speakers", type=int, default=None, help="DEBUG ONLY, invalidates the result")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report = run(
        args.data, Path(args.cache_root), skip_task2=args.skip_task2, limit_speakers=args.limit_speakers
    )
    print_summary(report)

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else out_dir / f"gating_pretrained_{ts}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[gating_pretrained] saved {out}")


if __name__ == "__main__":
    main()
