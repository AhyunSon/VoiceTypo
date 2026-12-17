"""VowelCNN: a small (~24k param) CNN over causal log-mel windows.

Kept small by design. The baseline experiment (LDA vs MLP on the same fixed MFCCs made no
difference) showed the bottleneck on this project is the fixed feature representation, not
classifier linearity/capacity -- and separately, the real constraint here is 32 speakers with
~22 recordings each: speaker variability, not samples-per-speaker. A model with enough capacity
to memorize training speakers' idiosyncrasies would look great in-sample and fail LOSO, so this
architecture is deliberately small rather than deep.

Input: (B, 1, WINDOW_SIZE, N_MELS) = (B, 1, 21, 40) causal, energy-relativized, per-band
standardized log-mel windows (see cnn_data.py). Checkpoints store the exact feature config used
to train them and refuse to load under a different one (mirrors VowelModel.load in model.py --
the guard against the train/inference feature mismatch that previously broke 'u' recognition,
95% -> 30%, on the LDA baseline).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from . import config

# Feature-config keys that, if they differ between checkpoint and current config.py, make the
# checkpoint's weights meaningless for the currently-computed features. "window" (WINDOW_SIZE,
# causal frames per example) is part of this snapshot alongside the mel/frame config.
_FEATURE_CONFIG_KEYS = ("SAMPLE_RATE", "FRAME_LEN", "HOP_LEN", "N_MELS", "MEL_FMIN", "MEL_FMAX")


def current_feature_config(window_size: int) -> dict:
    cfg = {k: getattr(config, k) for k in _FEATURE_CONFIG_KEYS}
    cfg["window"] = window_size
    return cfg


class VowelCNN(nn.Module):
    def __init__(self, n_classes: int, use_gender: bool = True, n_mels: int = config.N_MELS):
        super().__init__()
        self.use_gender = use_gender
        self.n_classes = n_classes
        self.n_mels = n_mels

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d((1, 2))  # freq 40 -> 20, time untouched

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(2)  # time 21->10, freq 20->10

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(2)  # time 10->5, freq 10->5

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(64 + 2, n_classes)  # +2 = gender one-hot (zeros when use_gender=False)

    def forward(self, x: torch.Tensor, gender: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, 1, WINDOW_SIZE, N_MELS). gender: (B,) long in {0, 1} (M=0, F=1) or None."""
        h = self.pool1(self.relu(self.bn1(self.conv1(x))))
        h = self.pool2(self.relu(self.bn2(self.conv2(h))))
        h = self.pool3(self.relu(self.bn3(self.conv3(h))))
        h = h.mean(dim=(2, 3))  # global average pool over time and freq -> (B, 64)

        onehot = torch.zeros(h.shape[0], 2, device=h.device, dtype=h.dtype)
        if self.use_gender and gender is not None:
            onehot.scatter_(1, gender.view(-1, 1).long(), 1.0)
        h = torch.cat([h, onehot], dim=1)  # (B, 66)

        h = self.dropout(h)
        return self.fc(h)


def save_checkpoint(
    path: str | Path,
    model: VowelCNN,
    mean,
    std,
    labels: list,
    use_gender: bool,
    window_size: int,
    extra: dict | None = None,
) -> None:
    import numpy as np

    payload = {
        "state_dict": model.state_dict(),
        "labels": list(labels),
        "mean": np.asarray(mean, dtype="float32"),
        "std": np.asarray(std, dtype="float32"),
        "use_gender": bool(use_gender),
        "window_size": int(window_size),
        "feature_config": current_feature_config(window_size),
    }
    if extra:
        payload["hyperparams"] = extra
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location=None) -> dict:
    payload = torch.load(path, map_location=map_location or "cpu", weights_only=False)

    saved_cfg = payload["feature_config"]
    current_cfg = current_feature_config(payload["window_size"])
    mismatches = {
        k: (saved_cfg[k], current_cfg[k]) for k in saved_cfg if saved_cfg.get(k) != current_cfg.get(k)
    }
    if mismatches:
        raise ValueError(
            f"checkpoint '{path}' was trained with a different feature config than the "
            f"currently loaded recognizer.config: {mismatches}. Refusing to load -- "
            f"retrain or fix config.py."
        )

    model = VowelCNN(n_classes=len(payload["labels"]), use_gender=payload["use_gender"])
    model.load_state_dict(payload["state_dict"])
    model.eval()

    return {
        "model": model,
        "labels": payload["labels"],
        "mean": payload["mean"],
        "std": payload["std"],
        "use_gender": payload["use_gender"],
        "window_size": payload["window_size"],
    }
