"""Audited AQHI station-hour windows on separate Hong Kong reporting-year clocks."""

from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .audit_aqhi import RAW, ZONE, split

STATIONS = (
    "Central/Western", "Southern", "Eastern", "Kwun Tong", "Kwai Chung", "Tsuen Wan",
    "Tseung Kwan O", "Yuen Long", "Tuen Mun", "Tung Chung", "Tai Po", "Sha Tin",
    "Tap Mun", "Causeway Bay", "Central", "Mong Kok",
)
TARGET = "Tuen Mun"
HISTORY = 24
HORIZON = 6
UNDERLYING_HOURS = 3
LOOKBACK = HISTORY - 1 + UNDERLYING_HOURS - 1
WIDTH = HISTORY * len(STATIONS)
MIN_DIRECT = 346
CLASSES = ("1–3", "4–6", "7+")
YEARS = {"train": 2022, "validation": 2023, "test": 2024}
AUDIT_COUNTS = {2022: [5077, 2822, 280], 2023: [4037, 2889, 172], 2024: [4954, 3019, 209]}
SNAPSHOT = "078e22a6f8196c43a859ae483a9d25147f3441c17f551b6469f7569991537935"
HOUR = pd.Timedelta(hours=1)


def snapshot_digest(years):
    """Hash the names and bytes of only the requested monthly CSVs in order."""
    digest = hashlib.sha256()
    for year in years:
        for month in range(1, 13):
            path = RAW / f"{year}{month:02d}_Eng.csv"
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def risk_class(values):
    """Encode direct published indices, including ordinal 11 for 10+."""
    values = np.asarray(values)
    if not np.isin(values, np.arange(1, 12)).all():
        raise ValueError("Risk labels require direct integer AQHI readings in 1–11")
    return np.digitize(values, [4, 7])


@dataclass
class Windows:
    origins: pd.DatetimeIndex
    X: np.ndarray
    y: np.ndarray
    current: np.ndarray

    def summary(self):
        missing = np.isnan(self.X)
        return {
            "windows": len(self.y), "class_counts": np.bincount(self.y, minlength=3).tolist(),
            "origin_days_with_high_target": self.origins[self.y == 2].normalize().nunique(),
            "complete_windows": int((~missing.any(axis=1)).sum()),
            "missing_cells": int(missing.sum()), "missing_fraction": float(missing.mean()),
            "first_origin": self.origins[0].isoformat(), "last_origin": self.origins[-1].isoformat(),
            "first_underlying_hour": (self.origins[0] - LOOKBACK * HOUR).isoformat(),
            "last_target_hour": (self.origins[-1] + HORIZON * HOUR).isoformat(),
        }


def build_windows(wide):
    """Use t-23…t for X, direct Tuen Mun at t for persistence and at t+6 for y.

    The input is one regular hourly block including explicit rows for archive gaps.
    The earliest predictor uses pollutants back to t-25. Apply the boundary
    and direct-reading filters before any imputation.
    """
    clock = wide.index
    if (len(clock) < LOOKBACK + HORIZON + 1 or str(clock.tz) != ZONE
            or not (clock[1:] - clock[:-1] == HOUR).all()):
        raise ValueError("Expected a complete, increasing hourly Hong Kong clock for one split")
    values = wide.loc[:, list(STATIONS)].to_numpy(dtype=float)
    target = values[:, STATIONS.index(TARGET)]
    origin = np.arange(LOOKBACK, len(clock) - HORIZON)
    direct = np.isfinite(values).sum(axis=1)
    totals = np.convolve(direct, np.ones(HISTORY, dtype=int), mode="valid")
    keep = ((totals[origin - (HISTORY - 1)] >= MIN_DIRECT)
            & np.isfinite(target[origin]) & np.isfinite(target[origin + HORIZON]))
    origin = origin[keep]
    # oldest hour first, with all 16 stations in audited order for each lag
    hours = origin[:, None] + np.arange(1 - HISTORY, 1)
    X = values[hours].reshape(len(origin), WIDTH)
    return Windows(clock[origin], X, risk_class(target[origin + HORIZON]), target[origin])


def load_windows(name):
    """Open one reporting year and reconcile its eligible counts with the prior audit."""
    year = YEARS[name]
    windows = build_windows(split(year))
    if np.bincount(windows.y, minlength=3).tolist() != AUDIT_COUNTS[year]:
        raise ValueError(f"{year} eligible class counts differ from the feasibility audit")
    return windows


def fit_preprocessor(X_train):
    """Fit 384 per-coordinate medians, then means and population scales, on train."""
    if X_train.shape[1] != WIDTH or np.isnan(X_train).all(axis=0).any():
        raise ValueError("Expected 384 training predictors, each with an observed median")
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)
