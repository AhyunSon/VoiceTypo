"""python -m recognizer.train_cnn --data ../voice_collector/data --vowel-set v7

Deployment training: trains the CNN on every speaker in --data (same "no holdout" spirit as
train.py -- LOSO numbers come from evaluate_cnn.py, never from this script) and saves a
checkpoint to models/vowel_cnn_<set>.pt.

`train_fold` is the reusable core, used both here (train_speaker_ids = every speaker) and from
evaluate_cnn.py (train_speaker_ids = 31 speakers for one LOSO fold). In both cases, `train_fold`
itself carves out `n_inner_val` speaker-disjoint speakers from train_speaker_ids for early
stopping -- those speakers' frames are never used for a gradient step, only to decide when to
stop and which epoch's weights to keep. The held-out LOSO test speaker (not part of
train_speaker_ids at all, in evaluate_cnn.py) never enters this function.
"""
from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import dataset
from .cnn_data import FrameWindowDataset, WINDOW_SIZE, build_all_speaker_utterances, compute_scaling
from .cnn_model import VowelCNN, save_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_inner_val_speakers(train_speaker_ids, fold_seed: int, n: int = 3) -> list:
    """Speaker-disjoint, deterministic given (sorted speaker ids, fold_seed): sort first so the
    input order never matters, then shuffle with a seed-only RNG and take the first n."""
    ids = sorted(train_speaker_ids)
    if len(ids) <= n:
        return []
    rng = random.Random(fold_seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    return sorted(shuffled[:n])


def _class_weights(counts: np.ndarray) -> np.ndarray:
    """Inverse class frequency, normalized to mean 1."""
    counts = np.maximum(counts, 1.0)
    inv = 1.0 / counts
    inv *= len(inv) / inv.sum()
    return inv.astype(np.float32)


def _eval_frame_accuracy(model: VowelCNN, loader: DataLoader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y, g in loader:
            x, y, g = x.to(device), y.to(device), g.to(device)
            pred = model(x, g).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.shape[0]
    return correct / total if total else 0.0


def train_fold(
    speaker_data: dict,
    train_speaker_ids: list,
    vowel_set: str,
    labels: list,
    use_gender: bool = True,
    fold_seed: int = 0,
    device=None,
    max_epochs: int = 60,
    patience: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    n_inner_val: int = 3,
    verbose: bool = False,
    label_policy: str = "whole",
) -> dict:
    """Trains one VowelCNN. Returns a dict with: model (best weights loaded, eval mode), mean,
    std (per-band scaling constants, computed from the core training speakers only), labels,
    use_gender, inner_val_speakers, best_epoch, best_inner_val_accuracy, history.

    label_policy controls TRAINING TARGETS ONLY (see cnn_data.FrameWindowDataset for the exact
    semantics, identical to pipeline.SpeakerFeatures.stacked). compute_scaling is deliberately
    NOT passed label_policy: scaling constants are about the input distribution, not labels, and
    stay computed from every frame of the included (training) recordings regardless of policy.
    """
    set_seed(fold_seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    inner_val_ids = select_inner_val_speakers(train_speaker_ids, fold_seed, n_inner_val)
    core_train_ids = [s for s in train_speaker_ids if s not in inner_val_ids]

    mean, std = compute_scaling(speaker_data, core_train_ids, vowel_set, include_calibration=True)

    train_ds = FrameWindowDataset(
        speaker_data, core_train_ids, vowel_set, labels, mean, std,
        include_calibration=True, label_policy=label_policy,
    )
    val_ds = (
        FrameWindowDataset(
            speaker_data, inner_val_ids, vowel_set, labels, mean, std,
            include_calibration=True, label_policy=label_policy,
        )
        if inner_val_ids
        else None
    )

    counts = train_ds.class_frame_counts(len(labels))
    weights = torch.tensor(_class_weights(counts), device=device)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0) if val_ds is not None else None

    model = VowelCNN(n_classes=len(labels), use_gender=use_gender).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(weight=weights)

    best_state = copy.deepcopy(model.state_dict())
    best_val_acc = -1.0
    best_epoch = 0
    epochs_since_improve = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        for x, y, g in train_loader:
            x, y, g = x.to(device), y.to(device), g.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x, g), y)
            loss.backward()
            optimizer.step()

        if val_loader is not None:
            val_acc = _eval_frame_accuracy(model, val_loader, device)
            history.append(val_acc)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_since_improve = 0
            else:
                epochs_since_improve += 1
            if verbose:
                print(f"  epoch {epoch:3d}  inner_val_frame_acc={val_acc:.4f}")
            if epochs_since_improve >= patience:
                break
        else:
            # No speakers left to carve an inner-val set from (train_speaker_ids too small):
            # no early-stopping signal available, so just keep the last epoch's weights.
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    model.load_state_dict(best_state)
    model.eval()

    return {
        "model": model,
        "mean": mean,
        "std": std,
        "labels": labels,
        "use_gender": use_gender,
        "inner_val_speakers": inner_val_ids,
        "best_epoch": best_epoch,
        "best_inner_val_accuracy": best_val_acc if val_loader is not None else None,
        "history": history,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vowel-set", required=True, choices=["v5", "v7"])
    ap.add_argument("--out", default=None, help="output .pt path (default: models/vowel_cnn_<set>.pt)")
    ap.add_argument("--no-gender", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-policy", choices=["whole", "nucleus"], default="whole",
                     help="training label policy (TRAINING TARGETS ONLY): "
                          "'whole' labels every frame of a vowel recording with that vowel (today's behavior); "
                          "'nucleus' relabels detected lead-in/lead-out silence frames as 'sil' and drops "
                          "ambiguous transition frames from training.")
    args = ap.parse_args()

    speaker_data = build_all_speaker_utterances(args.data)
    labels = dataset.vowel_set_labels(args.vowel_set)
    train_ids = sorted(speaker_data.keys())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"training on {len(train_ids)} speakers, device={device}, label_policy={args.label_policy}")

    result = train_fold(
        speaker_data,
        train_ids,
        args.vowel_set,
        labels,
        use_gender=not args.no_gender,
        fold_seed=args.seed,
        device=device,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        verbose=True,
        label_policy=args.label_policy,
    )

    out = Path(args.out) if args.out else Path("models") / f"vowel_cnn_{args.vowel_set}.pt"
    save_checkpoint(
        out,
        result["model"],
        result["mean"],
        result["std"],
        labels,
        use_gender=not args.no_gender,
        window_size=WINDOW_SIZE,
        extra={
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "label_policy": args.label_policy,
            "inner_val_speakers": result["inner_val_speakers"],
            "best_epoch": result["best_epoch"],
            "best_inner_val_accuracy": result["best_inner_val_accuracy"],
        },
    )
    print(
        f"saved {out} (use_gender={not args.no_gender}, inner_val_speakers={result['inner_val_speakers']}, "
        f"best_epoch={result['best_epoch']}, best_inner_val_accuracy={result['best_inner_val_accuracy']})"
    )


if __name__ == "__main__":
    main()
