"""Feature spec shared by training, evaluation and the exported model (see runtime/scoring.py, which mirrors transform()).

transform(): numeric columns are median-filled, optionally log-scaled, and standardised; categorical columns are one-hot
encoded. A column with many distinct values keeps its most common ones and sends the rest to an "other" slot; without
that slot an unknown value becomes all zeros. The spec is saved as features.json next to the model.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MAX_CATEGORIES = 30
OTHER = "__other__"
HEAVY_TAIL = 10.0  # log-scale a column when its 99th percentile is this many times its median, both counted from one


def heavy_tailed(x: pd.Series) -> bool:
    """True for columns like request counts or bytes: never negative, with a few values far above the rest.

    Left as they are, those few values set the scale and everything ordinary is squeezed together near zero.
    """
    if len(x) < 20 or float(x.min()) < 0:
        return False
    p50, p99 = np.quantile(x.to_numpy(dtype=float), [0.5, 0.99])
    return (p99 + 1.0) / (p50 + 1.0) >= HEAVY_TAIL


def squash(x: np.ndarray) -> np.ndarray:
    """log(1 + x), mirrored for negatives so a value never seen in training still maps somewhere sensible."""
    return np.sign(x) * np.log1p(np.abs(x))


class FeatureSpec:
    def __init__(self, numeric: list[str], categorical: dict[str, list[str]], median: dict[str, float],
                 mean: dict[str, float], std: dict[str, float], log: list[str] | None = None, other: list[str] | None = None) -> None:
        self.numeric, self.categorical, self.median, self.mean, self.std = numeric, categorical, median, mean, std
        self.log, self.other = list(log or []), list(other or [])

    @classmethod
    def fit(cls, df: pd.DataFrame, numeric: list[str], categorical: list[str], log_scale: bool = True,
            max_categories: int = MAX_CATEGORIES) -> "FeatureSpec":
        median = {c: float(df[c].median()) for c in numeric}
        raw = {c: df[c].fillna(median[c]).astype(float) for c in numeric}
        log = [c for c in numeric if log_scale and heavy_tailed(raw[c])]
        filled = {c: pd.Series(squash(raw[c].to_numpy())) if c in log else raw[c] for c in numeric}
        mean = {c: float(filled[c].mean()) for c in numeric}
        std = {c: (float(filled[c].std(ddof=0)) or 1.0) for c in numeric}
        cats: dict[str, list[str]] = {}
        other: list[str] = []
        for c in categorical:
            counts = df[c].dropna().astype(str).value_counts()
            if len(counts) > max_categories:
                keep = sorted(counts.index, key=lambda v: (-int(counts[v]), v))[:max_categories]
                cats[c] = sorted(keep) + [OTHER]
                other.append(c)
            else:
                cats[c] = sorted(counts.index)
        return cls(numeric, cats, median, mean, std, log, other)

    @property
    def names(self) -> list[str]:
        return list(self.numeric) + [f"{c}={v}" for c, vals in self.categorical.items() for v in vals]

    @property
    def dim(self) -> int:
        return len(self.numeric) + sum(len(v) for v in self.categorical.values())

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.numeric:
            x = df[c].astype(float).fillna(self.median[c]).to_numpy()
            if c in self.log:
                x = squash(x)
            cols.append((x - self.mean[c]) / self.std[c])
        for c, vals in self.categorical.items():
            s = df[c].astype(str).to_numpy()
            if c in self.other:
                s = np.where(np.isin(s, vals), s, OTHER)
            for v in vals:
                cols.append((s == v).astype(float))
        if not cols:
            return np.zeros((len(df), 0), dtype=np.float32)
        return np.stack(cols, axis=1).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"numeric": self.numeric, "categorical": self.categorical, "median": self.median,
                "mean": self.mean, "std": self.std, "log": self.log, "other": self.other, "names": self.names}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureSpec":
        return cls(d["numeric"], d["categorical"], d["median"], d["mean"], d["std"], d.get("log"), d.get("other"))
