"""python -m recognizer.confidence --data ../voice_collector/data --vowel-set v7

Confidence/coverage analysis for the "show an abstract shape when unsure" operating mode.

Runs the same LOSO protocol as evaluate.py (train on all other speakers, test on the held-out
speaker's own non-calibration recordings using their own ref_rms and gender head) but, instead
of collapsing straight to a single accuracy number, records every evaluated frame's
(stable_conf, predicted_vowel, true_label) so we can sweep the commit/abstain threshold and see
the accuracy-vs-coverage tradeoff that decides the installation's operating point.

Deliberately NOT implemented by importing evaluate.run_loso -- that function only returns
aggregates, not the raw per-frame tuples this analysis needs. Instead this module re-runs the
identical fold loop (train speakers, fit_head calls, batch_proba call) so the two evaluators stay
mechanically in lockstep without evaluate.py needing to change.

LOSO is the only conclusion basis for this project (see evaluate.py) -- same here.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, dataset
from .model import VowelModel
from .pipeline import build_all_speaker_features, load_wav_mono
from .streaming import batch_proba

# 0.00, 0.05, ..., 0.95, plus the currently-deployed 0.6 (already in the grid, kept explicit
# here so a future change to the step size can't silently drop it).
THRESHOLDS = sorted({round(i * 0.05, 2) for i in range(20)} | {config.CONFIDENT_THRESHOLD})
CALIBRATION_BIN_WIDTH = 0.1


def collect_loso_frames(data_dir, vowel_set: str, head: str = "gender", device: str = "all") -> dict:
    """Same fold structure as evaluate.run_loso, but returns raw per-frame/per-utterance
    records instead of pre-aggregated accuracy so the caller can sweep thresholds."""
    speaker_feats = build_all_speaker_features(data_dir)
    if device == "ufo":
        speaker_feats = {
            sid: s
            for sid, s in speaker_feats.items()
            if dataset.is_ufo_device(s.tokens_feats[0][0].device_label)
        }
    labels = dataset.vowel_set_labels(vowel_set)

    frame_records = []  # dicts: conf, pred, true, speaker
    utt_records = []  # dicts: true, speaker, frames=[(conf, pred), ...]

    for held_out_id, held_out in speaker_feats.items():
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        X_all, y_all = [], []
        X_gender, y_gender = [], []
        for s in train_speakers:
            X, y = s.stacked(vowel_set, include_calibration=True)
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

        for tok, _feat in held_out.tokens_feats:
            if tok.is_calibration or tok.label not in labels:
                continue
            wav = load_wav_mono(tok.wav_path)
            gender_arg = held_out.gender if head == "gender" else None
            results = batch_proba(wav, model, held_out.ref_rms, gender=gender_arg)
            if not results:
                continue

            utt_frames = []
            for r in results:
                frame_records.append(
                    {
                        "conf": r["stable_conf"],
                        "pred": r["vowel"],
                        "true": tok.label,
                        "speaker": held_out_id,
                    }
                )
                utt_frames.append((r["stable_conf"], r["vowel"]))
            utt_records.append({"true": tok.label, "speaker": held_out_id, "frames": utt_frames})

    return {
        "n_speakers": len(speaker_feats),
        "frame_records": frame_records,
        "utt_records": utt_records,
    }


def frame_sweep(frame_records: list[dict], thresholds=THRESHOLDS) -> list[dict]:
    confs = np.array([f["conf"] for f in frame_records])
    correct = np.array([f["pred"] == f["true"] for f in frame_records])
    n_total = len(frame_records)

    rows = []
    for t in thresholds:
        mask = confs >= t
        n_covered = int(mask.sum())
        rows.append(
            {
                "threshold": t,
                "coverage": n_covered / n_total if n_total else None,
                "n_covered": n_covered,
                "accuracy_covered": float(correct[mask].mean()) if n_covered else None,
            }
        )
    return rows


def utterance_sweep(utt_records: list[dict], thresholds=THRESHOLDS) -> list[dict]:
    n_total = len(utt_records)
    rows = []
    for t in thresholds:
        n_covered = 0
        n_correct_covered = 0
        n_correct_all = 0  # uncovered utterances count as wrong
        for utt in utt_records:
            covered_frames = [p for c, p in utt["frames"] if c >= t]
            if not covered_frames:
                continue  # uncovered -> wrong in accuracy_all, excluded from accuracy_covered
            pred = Counter(covered_frames).most_common(1)[0][0]
            is_correct = pred == utt["true"]
            n_covered += 1
            n_correct_covered += int(is_correct)
            n_correct_all += int(is_correct)
        rows.append(
            {
                "threshold": t,
                "coverage": n_covered / n_total if n_total else None,
                "n_covered": n_covered,
                "accuracy_covered": n_correct_covered / n_covered if n_covered else None,
                "accuracy_all": n_correct_all / n_total if n_total else None,
            }
        )
    return rows


def per_class_table(frame_records: list[dict], threshold: float) -> dict:
    by_class = defaultdict(list)
    for f in frame_records:
        by_class[f["true"]].append(f)

    table = {}
    for label, frames in sorted(by_class.items()):
        confs = np.array([f["conf"] for f in frames])
        correct = np.array([f["pred"] == f["true"] for f in frames])
        mask = confs >= threshold
        n_covered = int(mask.sum())
        n_uncovered = len(frames) - n_covered
        table[label] = {
            "n_frames": len(frames),
            "accuracy_unfiltered": float(correct.mean()),  # accuracy with no gating at all
            "coverage": n_covered / len(frames),
            "accuracy_covered": float(correct[mask].mean()) if n_covered else None,
            "accuracy_uncovered": float(correct[~mask].mean()) if n_uncovered else None,
        }
    return table


def calibration_table(frame_records: list[dict], bin_width: float = CALIBRATION_BIN_WIDTH) -> list[dict]:
    confs = np.array([f["conf"] for f in frame_records])
    correct = np.array([f["pred"] == f["true"] for f in frame_records])

    n_bins = int(round(1.0 / bin_width))
    rows = []
    for i in range(n_bins):
        lo, hi = i * bin_width, (i + 1) * bin_width
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        n = int(mask.sum())
        rows.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "n_frames": n,
                "mean_conf": float(confs[mask].mean()) if n else None,
                "accuracy": float(correct[mask].mean()) if n else None,
            }
        )
    return rows


def run(data_dir: str, vowel_set: str, head: str = "gender", device: str = "all") -> dict:
    collected = collect_loso_frames(data_dir, vowel_set, head=head, device=device)
    frame_records = collected["frame_records"]
    utt_records = collected["utt_records"]

    report = {
        "vowel_set": vowel_set,
        "device": device,
        "head": head,
        "n_speakers": collected["n_speakers"],
        "n_frames": len(frame_records),
        "n_utterances": len(utt_records),
        "current_threshold": config.CONFIDENT_THRESHOLD,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "frame_sweep": frame_sweep(frame_records),
        "utterance_sweep": utterance_sweep(utt_records),
        "per_class_at_current_threshold": per_class_table(frame_records, config.CONFIDENT_THRESHOLD),
        "calibration": calibration_table(frame_records),
    }
    return report


# -- printing -----------------------------------------------------------------------------------


def _fmt(x, pct=True, width=7):
    if x is None:
        return " " * (width - 1) + "-"
    if pct:
        return f"{x * 100:{width - 1}.1f}%"
    return f"{x:{width}.3f}"


def print_summary(report: dict) -> None:
    print(f"\n=== confidence/coverage report: vowel_set={report['vowel_set']} device={report['device']} "
          f"head={report['head']} ===")
    print(f"n_speakers={report['n_speakers']}  n_utterances={report['n_utterances']}  n_frames={report['n_frames']}")

    print("\n-- frame-level sweep --")
    print(f"{'thresh':>7} {'coverage':>9} {'n_covered':>10} {'acc_covered':>12}")
    for row in report["frame_sweep"]:
        print(
            f"{row['threshold']:>7.2f} {_fmt(row['coverage']):>9} {row['n_covered']:>10d} "
            f"{_fmt(row['accuracy_covered']):>12}"
        )

    print("\n-- utterance-level sweep --")
    print(f"{'thresh':>7} {'coverage':>9} {'n_covered':>10} {'acc_covered':>12} {'acc_all':>9}")
    for row in report["utterance_sweep"]:
        print(
            f"{row['threshold']:>7.2f} {_fmt(row['coverage']):>9} {row['n_covered']:>10d} "
            f"{_fmt(row['accuracy_covered']):>12} {_fmt(row['accuracy_all']):>9}"
        )

    t = report["current_threshold"]
    print(f"\n-- per-class table at threshold={t} --")
    print(f"{'class':>6} {'n_frames':>9} {'acc_unfilt':>11} {'coverage':>9} {'acc_covered':>12} {'acc_uncovered':>14}")
    for label, row in report["per_class_at_current_threshold"].items():
        print(
            f"{label:>6} {row['n_frames']:>9d} {_fmt(row['accuracy_unfiltered']):>11} "
            f"{_fmt(row['coverage']):>9} {_fmt(row['accuracy_covered']):>12} {_fmt(row['accuracy_uncovered']):>14}"
        )

    print("\n-- calibration (bin mean_conf vs observed accuracy) --")
    print(f"{'bin':>11} {'n_frames':>9} {'mean_conf':>10} {'accuracy':>9}")
    for row in report["calibration"]:
        bin_label = f"[{row['bin_low']:.1f},{row['bin_high']:.1f}]"
        print(
            f"{bin_label:>11} {row['n_frames']:>9d} {_fmt(row['mean_conf'], pct=False, width=10):>10} "
            f"{_fmt(row['accuracy']):>9}"
        )
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vowel-set", required=True, choices=["v5", "v7"])
    ap.add_argument("--head", choices=["gender", "all"], default="gender")
    ap.add_argument(
        "--device",
        choices=["all", "ufo"],
        default="all",
        help="restrict the entire experiment (train + test speakers) to UFO-mic speakers only",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report = run(args.data, args.vowel_set, head=args.head, device=args.device)

    out = Path(args.out) if args.out else None
    if out is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path("reports") / f"confidence_{args.vowel_set}_{args.device}_{ts}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print_summary(report)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
