"""VowelModel: per-gender LDA heads, trained with sklearn but saved/loaded as plain coefficients.

Only coef_/intercept_/classes_ are persisted (to .npz), so loading and running a model at
inference time needs numpy only -- sklearn is a train/evaluate-time dependency, not a
deployment one. The decision rule reproduced here is exactly what sklearn's
LinearDiscriminantAnalysis.predict_proba does for the multiclass case:
    scores = X @ coef_.T + intercept_
    proba  = softmax(scores)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config

HEAD_KEYS = ("all", "M", "F")

# Snapshot of every config value that changes the feature vector. If a saved model's snapshot
# disagrees with the currently imported config, loading it is refused -- this is the guard
# against the train/inference feature mismatch that previously broke 'u' recognition (95%->30%).
_FEATURE_CONFIG_KEYS = (
    "SAMPLE_RATE",
    "FRAME_LEN",
    "HOP_LEN",
    "N_MELS",
    "MEL_FMIN",
    "MEL_FMAX",
    "N_MFCC",
    "SMOOTH_FRAMES",
)


def _current_feature_config() -> dict:
    return {k: getattr(config, k) for k in _FEATURE_CONFIG_KEYS}


def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


class VowelModel:
    def __init__(self, vowel_set: str, feature_dim: int):
        self.vowel_set = vowel_set
        self.feature_dim = feature_dim
        self.heads: dict[str, dict] = {}
        self.feature_config = _current_feature_config()

    # -- training -----------------------------------------------------------------
    def fit_head(self, key: str, X: np.ndarray, y: np.ndarray) -> None:
        """key in {'all','M','F'}. Requires >=2 classes present in y."""
        if key not in HEAD_KEYS:
            raise ValueError(f"unknown head key: {key!r}")
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        clf = LinearDiscriminantAnalysis(solver="svd")
        clf.fit(X, y)
        self.heads[key] = {
            "classes": [str(c) for c in clf.classes_],
            "coef": np.asarray(clf.coef_, dtype=np.float64).copy(),
            "intercept": np.asarray(clf.intercept_, dtype=np.float64).copy(),
        }

    # -- inference ------------------------------------------------------------------
    def _resolve_head(self, gender: str | None) -> str:
        if gender in ("M", "F") and gender in self.heads:
            return gender
        return "all"

    def predict_proba(self, X: np.ndarray, gender: str | None = None) -> tuple[list[str], np.ndarray]:
        """Returns (classes, probs) with probs shape (n_samples, n_classes)."""
        X = np.atleast_2d(X)
        if X.shape[1] != self.feature_dim:
            raise ValueError(f"expected feature_dim={self.feature_dim}, got {X.shape[1]}")
        key = self._resolve_head(gender)
        head = self.heads[key]
        scores = X @ head["coef"].T + head["intercept"]
        probs = _softmax(scores)
        return head["classes"], probs

    # -- persistence -----------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        payload = {
            "vowel_set": np.array(self.vowel_set),
            "feature_dim": np.array(self.feature_dim),
        }
        for k, v in self.feature_config.items():
            payload[f"cfg_{k}"] = np.array(v)
        for key in self.heads:
            h = self.heads[key]
            payload[f"head_{key}_classes"] = np.array(h["classes"])
            payload[f"head_{key}_coef"] = h["coef"]
            payload[f"head_{key}_intercept"] = h["intercept"]
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "VowelModel":
        with np.load(path, allow_pickle=False) as npz:
            vowel_set = str(npz["vowel_set"])
            feature_dim = int(npz["feature_dim"])

            saved_cfg = {k: npz[f"cfg_{k}"].item() for k in _FEATURE_CONFIG_KEYS if f"cfg_{k}" in npz}
            current_cfg = _current_feature_config()
            mismatches = {
                k: (saved_cfg[k], current_cfg[k]) for k in saved_cfg if saved_cfg[k] != current_cfg[k]
            }
            if mismatches:
                raise ValueError(
                    f"model '{path}' was trained with a different feature config than the "
                    f"currently loaded recognizer.config: {mismatches}. Refusing to load -- "
                    f"retrain or fix config.py."
                )

            model = cls(vowel_set=vowel_set, feature_dim=feature_dim)
            model.feature_config = saved_cfg
            for key in HEAD_KEYS:
                classes_key = f"head_{key}_classes"
                if classes_key not in npz:
                    continue
                model.heads[key] = {
                    "classes": [str(c) for c in npz[classes_key]],
                    "coef": npz[f"head_{key}_coef"],
                    "intercept": npz[f"head_{key}_intercept"],
                }
        return model
