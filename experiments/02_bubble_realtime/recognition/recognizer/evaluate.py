"""python -m recognizer.evaluate --data data --vowel-set v7

Leave-one-speaker-out: for each speaker, train on everyone else, evaluate on that speaker's
own non-calibration tokens using their own calibration-derived ref_rms and gender head.
LOSO is the only conclusion basis for this project -- LOTO (leave-one-take-out) was already
shown to overestimate accuracy and must not be reported.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, dataset, nucleus
from .model import VowelModel
from .pipeline import build_all_speaker_features, load_wav_mono
from .streaming import batch_proba, utterance_vote


def run_loso(
    data_dir: str,
    vowel_set: str,
    head: str = "gender",
    device: str = "all",
    label_policy: str = "whole",
    exclude_qc_failed: bool = False,
) -> dict:
    """label_policy controls TRAINING labels only (see pipeline.SpeakerFeatures.stacked).
    Evaluation is unchanged by label_policy: every frame of every held-out non-calibration
    token is still scored against that token's own vowel label, exactly as before, so
    "whole" must reproduce the pre-existing baseline numbers exactly and both policies stay
    comparable (same denominator, same test tokens, same voting rule).

    exclude_qc_failed also affects TRAINING DATA ONLY (passed through to every s.stacked()
    call that builds the training set below). The held-out evaluation loop further down is
    untouched by it -- the test set stays every held-out speaker's non-calibration tokens,
    regardless of qc_passed, so results stay comparable to the default (False) run."""
    speaker_feats = build_all_speaker_features(data_dir)
    if device == "ufo":
        speaker_feats = {
            sid: s
            for sid, s in speaker_feats.items()
            if dataset.is_ufo_device(s.tokens_feats[0][0].device_label)
        }
    labels = dataset.vowel_set_labels(vowel_set)

    frame_correct = frame_total = 0
    utt_correct = utt_total = 0
    nucleus_frame_correct = nucleus_frame_total = 0  # secondary diagnostic only
    silence_frame_correct = silence_frame_total = 0  # silence frames INSIDE vowel recordings
    per_pitch = defaultdict(lambda: [0, 0])  # pitch -> [correct, total] (utterance-level)
    per_class_recall = defaultdict(lambda: [0, 0])  # true label -> [correct, total] (utterance-level)
    confusion = defaultdict(Counter)  # true label -> Counter(predicted label)
    per_speaker = {}

    for held_out_id, held_out in speaker_feats.items():
        train_speakers = [s for sid, s in speaker_feats.items() if sid != held_out_id]

        X_all, y_all = [], []
        X_gender, y_gender = [], []
        for s in train_speakers:
            X, y = s.stacked(
                vowel_set,
                include_calibration=True,
                label_policy=label_policy,
                exclude_qc_failed=exclude_qc_failed,
            )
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

        spk_frame_correct = spk_frame_total = 0
        spk_utt_correct = spk_utt_total = 0

        for tok, _feat in held_out.tokens_feats:
            if tok.is_calibration or tok.label not in labels:
                continue
            wav = load_wav_mono(tok.wav_path)
            gender_arg = held_out.gender if head == "gender" else None
            results = batch_proba(wav, model, held_out.ref_rms, gender=gender_arg)
            if not results:
                continue

            frame_preds = [r["vowel"] for r in results]
            frame_hits = sum(1 for p in frame_preds if p == tok.label)
            frame_correct += frame_hits
            frame_total += len(frame_preds)
            spk_frame_correct += frame_hits
            spk_frame_total += len(frame_preds)

            # Secondary diagnostic only (does not affect any evaluation decision above):
            # accuracy restricted to this recording's own nucleus frames. Evaluation
            # ground truth/denominator above is untouched by this.
            frame_cls = nucleus.classify_frames(wav)
            if len(frame_cls) == len(frame_preds):
                nuc_mask = frame_cls == "nucleus"
                nucleus_frame_total += int(nuc_mask.sum())
                nucleus_frame_correct += sum(
                    1 for i, p in enumerate(frame_preds) if nuc_mask[i] and p == tok.label
                )
                # Secondary diagnostic: frame-level silence recall inside vowel recordings only.
                # Count frames the nucleus classifier marked as silence, within vowel (non-silence)
                # recordings, that the model predicted correctly as SILENCE_LABEL.
                if not tok.is_silence:
                    sil_mask = frame_cls == "silence"
                    silence_frame_total += int(sil_mask.sum())
                    silence_frame_correct += sum(
                        1 for i, p in enumerate(frame_preds) if sil_mask[i] and p == config.SILENCE_LABEL
                    )

            predicted = utterance_vote(results)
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
            "device_label": held_out.tokens_feats[0][0].device_label,
            "utterance_accuracy": spk_utt_correct / spk_utt_total if spk_utt_total else None,
            "frame_accuracy": spk_frame_correct / spk_frame_total if spk_frame_total else None,
            "n_utterances": spk_utt_total,
        }

    report = {
        "vowel_set": vowel_set,
        "device": device,
        "head": head,
        "label_policy": label_policy,
        "exclude_qc_failed": exclude_qc_failed,
        "n_speakers": len(speaker_feats),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "utterance_accuracy": utt_correct / utt_total if utt_total else None,
        "frame_accuracy": frame_correct / frame_total if frame_total else None,
        # SECONDARY diagnostic, not the headline metric: frame accuracy restricted to
        # each test recording's own nucleus frames (same model/predictions, same
        # evaluation protocol -- just a different, smaller denominator). Evaluation
        # itself is identical regardless of label_policy; this is purely a reported
        # diagnostic computed alongside it.
        "nucleus_only_frame_accuracy": (
            nucleus_frame_correct / nucleus_frame_total if nucleus_frame_total else None
        ),
        "n_utterances": utt_total,
        "n_frames": frame_total,
        "n_nucleus_frames": nucleus_frame_total,
        # Secondary diagnostic: frame-level silence recall inside vowel recordings only.
        # Fraction of frames that the nucleus classifier marked as silence, within vowel
        # recordings, that the model predicted as the silence class. Does not affect
        # any existing metric or evaluation decision.
        "silence_frame_recall_in_vowel_recordings": (
            silence_frame_correct / silence_frame_total if silence_frame_total else None
        ),
        "n_silence_frames_in_vowel_recordings": silence_frame_total,
        "accuracy_by_pitch": {p: c / t for p, (c, t) in per_pitch.items()},
        "recall_by_class": {c: correct / t for c, (correct, t) in per_class_recall.items()},
        "confusion_matrix": {true: dict(preds) for true, preds in confusion.items()},
        "per_speaker": per_speaker,
    }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vowel-set", required=True, choices=["v5", "v7"])
    ap.add_argument("--head", choices=["gender", "all"], default="gender")
    ap.add_argument("--device", choices=["all", "ufo"], default="all",
                     help="restrict the entire experiment (train + test speakers) to UFO-mic speakers only")
    ap.add_argument("--label-policy", choices=["whole", "nucleus"], default="whole",
                     help="training label policy (TRAINING LABELS ONLY -- evaluation protocol is unchanged): "
                          "'whole' labels every frame of a vowel recording with that vowel (today's behavior); "
                          "'nucleus' relabels detected lead-in/lead-out silence frames as 'sil' and drops "
                          "ambiguous transition frames from training.")
    ap.add_argument("--exclude-qc-failed", action="store_true",
                     help="drop tok.qc_passed == False recordings from TRAINING only (ablation; "
                          "the held-out evaluation/test set is unaffected and stays identical).")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report = run_loso(
        args.data,
        args.vowel_set,
        head=args.head,
        device=args.device,
        label_policy=args.label_policy,
        exclude_qc_failed=args.exclude_qc_failed,
    )

    out = Path(args.out) if args.out else None
    if out is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path("reports") / f"eval_{args.vowel_set}_{ts}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"label_policy       = {report['label_policy']}")
    print(f"utterance_accuracy = {report['utterance_accuracy']:.4f}  (n={report['n_utterances']})")
    print(f"frame_accuracy     = {report['frame_accuracy']:.4f}  (n={report['n_frames']})")
    nofa = report["nucleus_only_frame_accuracy"]
    print(
        f"nucleus_only_frame_accuracy (secondary diagnostic) = "
        f"{nofa:.4f}  (n={report['n_nucleus_frames']})" if nofa is not None else
        "nucleus_only_frame_accuracy (secondary diagnostic) = n/a"
    )
    print(f"saved {out}")


if __name__ == "__main__":
    main()
