"""python -m recognizer.train --data data --vowel-set v7

Trains on every speaker in --data (no holdout -- see evaluate.py for LOSO numbers; never
report accuracy from a model trained this way, train.py uses the full dataset by design).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .model import VowelModel
from .pipeline import build_all_speaker_features

HEADS_BY_GENDER = {"all": None, "M": "M", "F": "F"}


def train_model(data_dir: str, vowel_set: str) -> VowelModel:
    speaker_feats = build_all_speaker_features(data_dir)

    X_all, y_all = [], []
    X_by_gender: dict[str, list] = {"M": [], "F": []}
    y_by_gender: dict[str, list] = {"M": [], "F": []}

    for spk in speaker_feats.values():
        X, y = spk.stacked(vowel_set, include_calibration=True)
        if X.shape[0] == 0:
            continue
        X_all.append(X)
        y_all.append(y)
        if spk.gender in X_by_gender:
            X_by_gender[spk.gender].append(X)
            y_by_gender[spk.gender].append(y)

    X_all = np.concatenate(X_all)
    y_all = np.concatenate(y_all)
    model = VowelModel(vowel_set=vowel_set, feature_dim=X_all.shape[1])
    model.fit_head("all", X_all, y_all)

    for gender in ("M", "F"):
        if X_by_gender[gender]:
            Xg = np.concatenate(X_by_gender[gender])
            yg = np.concatenate(y_by_gender[gender])
            if len(set(yg.tolist())) >= 2:
                model.fit_head(gender, Xg, yg)

    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vowel-set", required=True, choices=["v5", "v7"])
    ap.add_argument("--out", default=None, help="output .npz path (default: models/vowel_<set>.npz)")
    args = ap.parse_args()

    model = train_model(args.data, args.vowel_set)

    out = Path(args.out) if args.out else Path("models") / f"vowel_{args.vowel_set}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"saved {out} (heads: {sorted(model.heads.keys())}, feature_dim={model.feature_dim})")


if __name__ == "__main__":
    main()
