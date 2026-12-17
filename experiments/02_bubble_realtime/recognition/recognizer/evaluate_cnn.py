"""python -m recognizer.evaluate_cnn --data ../voice_collector/data --vowel-set v7 [--folds N] [--no-gender] [--out path]

Leave-one-speaker-out for the log-mel CNN. One fold per speaker: train on everyone else (minus
`n_inner_val` speakers carved out for early stopping, see train_cnn.train_fold), evaluate on the
held-out speaker's own non-calibration recordings using their own calibration-derived ref_rms.
LOSO is the only conclusion basis for this project -- LOTO was already shown to overestimate
accuracy here and must not be reported.

Per-frame CNN posteriors get the same causal 200ms stability averaging the baseline uses
(features.causal_moving_average(probs, window=config.STABLE_FRAMES), exactly what
streaming.py's StreamingVowelRecognizer/batch_proba do) before taking the per-frame argmax, and
the per-utterance decision is the same majority vote (streaming.utterance_vote) -- so these
numbers are directly comparable to recognizer/evaluate.py's LDA LOSO report.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import config, dataset, features
from .cnn_data import GENDER_INDEX, build_all_speaker_utterances, windows_for_utterance
from .streaming import utterance_vote
from .train_cnn import train_fold


def run_loso_cnn(
    data_dir: str,
    vowel_set: str,
    folds: int | None = None,
    use_gender: bool = True,
    seed: int = 0,
    max_epochs: int = 60,
    patience: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device_filter: str = "all",
    label_policy: str = "whole",
) -> dict:
    """label_policy controls TRAINING TARGETS ONLY (see cnn_data.FrameWindowDataset / train_cnn.
    train_fold). Evaluation is unchanged by label_policy: every frame of every held-out
    non-calibration token is still scored against that token's own vowel label with the same
    200ms causal stability averaging and majority vote, exactly as before -- "whole" must
    reproduce the pre-existing baseline numbers and both policies stay comparable (same
    denominator, same test tokens, same voting rule)."""
    speaker_data = build_all_speaker_utterances(data_dir)
    if device_filter == "ufo":
        speaker_data = {
            sid: s
            for sid, s in speaker_data.items()
            if dataset.is_ufo_device(s.tokens_logmel[0][0].device_label)
        }
    labels = dataset.vowel_set_labels(vowel_set)
    label_set = set(labels)
    all_ids = sorted(speaker_data.keys())
    fold_ids = all_ids[:folds] if folds else all_ids

    device = "cuda" if torch.cuda.is_available() else "cpu"

    frame_correct = frame_total = 0
    utt_correct = utt_total = 0
    per_pitch = defaultdict(lambda: [0, 0])
    per_class_recall = defaultdict(lambda: [0, 0])
    confusion = defaultdict(Counter)
    per_speaker = {}

    for held_out_id in fold_ids:
        held_out = speaker_data[held_out_id]
        train_ids = [sid for sid in all_ids if sid != held_out_id]

        result = train_fold(
            speaker_data,
            train_ids,
            vowel_set,
            labels,
            use_gender=use_gender,
            fold_seed=seed,
            device=device,
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            label_policy=label_policy,
        )
        model = result["model"].to(device)
        model.eval()
        mean, std = result["mean"], result["std"]
        g_idx = GENDER_INDEX.get(held_out.gender, 0)

        spk_frame_correct = spk_frame_total = 0
        spk_utt_correct = spk_utt_total = 0

        for tok, logmel in held_out.tokens_logmel:
            if tok.is_calibration or tok.label not in label_set:
                continue
            windows = windows_for_utterance(logmel, mean, std)
            if windows.shape[0] == 0:
                continue

            with torch.no_grad():
                x = torch.from_numpy(windows).unsqueeze(1).to(device)  # (T, 1, WINDOW_SIZE, N_MELS)
                g = torch.full((x.shape[0],), g_idx, dtype=torch.long, device=device)
                probs = torch.softmax(model(x, g), dim=1).cpu().numpy()

            avg_probs = features.causal_moving_average(probs, window=config.STABLE_FRAMES)
            pred_idx = avg_probs.argmax(axis=1)
            frame_preds = [labels[i] for i in pred_idx]

            frame_hits = sum(1 for p in frame_preds if p == tok.label)
            frame_correct += frame_hits
            frame_total += len(frame_preds)
            spk_frame_correct += frame_hits
            spk_frame_total += len(frame_preds)

            predicted = utterance_vote([{"vowel": p} for p in frame_preds])
            is_correct = predicted == tok.label
            utt_correct += int(is_correct)
            utt_total += 1
            spk_utt_correct += int(is_correct)
            spk_utt_total += 1

            per_pitch[tok.pitch][0] += int(is_correct)
            per_pitch[tok.pitch][1] += 1
            per_class_recall[tok.label][0] += int(is_correct)
            per_class_recall[tok.label][1] += 1
            confusion[tok.label][predicted] += 1

        per_speaker[held_out_id] = {
            "gender": held_out.gender,
            "device_label": held_out.tokens_logmel[0][0].device_label,
            "utterance_accuracy": spk_utt_correct / spk_utt_total if spk_utt_total else None,
            "frame_accuracy": spk_frame_correct / spk_frame_total if spk_frame_total else None,
            "n_utterances": spk_utt_total,
            "inner_val_speakers": result["inner_val_speakers"],
            "best_epoch": result["best_epoch"],
            "best_inner_val_accuracy": result["best_inner_val_accuracy"],
        }

    report = {
        "vowel_set": vowel_set,
        "device": device_filter,
        "label_policy": label_policy,
        "n_speakers": len(fold_ids),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "utterance_accuracy": utt_correct / utt_total if utt_total else None,
        "frame_accuracy": frame_correct / frame_total if frame_total else None,
        "n_utterances": utt_total,
        "n_frames": frame_total,
        "accuracy_by_pitch": {p: c / t for p, (c, t) in per_pitch.items()},
        "recall_by_class": {c: correct / t for c, (correct, t) in per_class_recall.items()},
        "confusion_matrix": {true: dict(preds) for true, preds in confusion.items()},
        "per_speaker": per_speaker,
        "use_gender": use_gender,
        "hyperparams": {
            "architecture": "VowelCNN",
            "max_epochs": max_epochs,
            "patience": patience,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "n_inner_val": 3,
        },
    }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vowel-set", required=True, choices=["v5", "v7"])
    ap.add_argument("--folds", type=int, default=None, help="evaluate only the first N speakers (pilot runs)")
    ap.add_argument("--no-gender", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["all", "ufo"], default="all",
                     help="restrict the entire experiment (train + test speakers) to UFO-mic speakers only")
    ap.add_argument("--label-policy", choices=["whole", "nucleus"], default="whole",
                     help="training label policy (TRAINING TARGETS ONLY -- evaluation protocol is unchanged): "
                          "'whole' labels every frame of a vowel recording with that vowel (today's behavior); "
                          "'nucleus' relabels detected lead-in/lead-out silence frames as 'sil' and drops "
                          "ambiguous transition frames from training.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    report = run_loso_cnn(
        args.data,
        args.vowel_set,
        folds=args.folds,
        use_gender=not args.no_gender,
        seed=args.seed,
        device_filter=args.device,
        label_policy=args.label_policy,
    )
    elapsed = time.time() - t0

    out = Path(args.out) if args.out else None
    if out is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path("reports") / f"eval_cnn_{args.vowel_set}_{ts}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"label_policy       = {report['label_policy']}")
    print(f"utterance_accuracy = {report['utterance_accuracy']:.4f}  (n={report['n_utterances']})")
    print(f"frame_accuracy     = {report['frame_accuracy']:.4f}  (n={report['n_frames']})")
    print(f"elapsed            = {elapsed:.1f}s for {report['n_speakers']} fold(s)")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
