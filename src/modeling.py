"""Chronological river samples, training-fitted preprocessing and KNN pipelines."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .audit_data import CLASSES, SPLITS, TARGET, audit_labels, inspect_measurements, load_snapshot
from .scf import scatter_matrices, solve_trace_ratio


# Fixed from the river predictor inventory. Identifiers and both microbial fields
# are deliberately outside the predictor allowlist.
FEATURES = (
    "5-Day Biochemical Oxygen Demand (mg/L)",
    "Ammonia-Nitrogen (mg/L)",
    "Barium (μg/L)",
    "Chemical Oxygen Demand (mg/L)",
    "Chloride (mg/L)",
    "Chlorophyll-𝘢 (μg/L)",
    "Conductivity (μS/cm)",
    "Copper (μg/L)",
    "Dissolved Oxygen (mg/L)",
    "Fluoride (mg/L)",
    "Iron (μg/L)",
    "Manganese (μg/L)",
    "Nickel (μg/L)",
    "Nitrate-Nitrogen (mg/L)",
    "Nitrite-Nitrogen (mg/L)",
    "Orthophosphate Phosphorus (mg/L)",
    "pH",
    "Phaeopigment (μg/L)",
    "Silica (as SiO₂) (mg/L)",
    "Suspended solids (mg/L)",
    "Total Kjeldahl Nitrogen (mg/L)",
    "Total Organic Carbon (mg/L)",
    "Total Phosphorus (mg/L)",
    "Total Solids (mg/L)",
    "Total Volatile Solids (mg/L)",
    "Turbidity (NTU)",
    "Water Temperature (°C)",
    "Zinc (μg/L)",
)
LOG_COLUMNS = {
    "raw": (),
    "two_tails": (FEATURES[0], "Turbidity (NTU)"),
    "chemistry": tuple(name for name in FEATURES if name not in {
        "pH", "Water Temperature (°C)", "Dissolved Oxygen (mg/L)"
    }),
}
METHODS = ("Unreduced", "PCA", "SCF")


@dataclass
class Samples:
    """Predictors and encoded labels on matching station-date keys."""

    X: pd.DataFrame
    y: pd.Series
    exclusions: dict

    def counts(self):
        return {"raw": len(self.y) + sum(self.exclusions.values()), "labeled": len(self.y),
                "excluded": self.exclusions,
                "class_counts": self.y.value_counts().reindex(range(3), fill_value=0).tolist()}


def prepare_samples(frame):
    """Substitute half of each predictor bound and classify definite target intervals."""
    frame = frame.set_index(["Station", "Dates"], verify_integrity=True).sort_index()
    target = frame[TARGET].str.strip()
    counts = pd.to_numeric(target.str.removeprefix("<"), errors="coerce")
    labels = audit_labels(counts.where(np.isfinite(counts)), target.str.startswith("<"))
    eligible = labels != "Unassigned"
    missing_target = target.isna() | target.isin(["", "null"])
    exclusions = {
        "missing_target": int(missing_target.sum()),
        "invalid_or_ambiguous_target": int((~eligible & ~missing_target).sum()),
    }
    # The target never undergoes predictor substitution or imputation.
    _, left, numbers = inspect_measurements(frame.loc[eligible, list(FEATURES)])
    X = numbers.astype(float)
    X = X.mask(left, X / 2)
    y = labels.loc[eligible].map({label: i for i, label in enumerate(CLASSES[:3])}).astype(int)
    return Samples(X, y, exclusions)


def load_split(name):
    """Open only the annual files belonging to the requested sampling period."""
    first, last = SPLITS[name]
    frame, _ = load_snapshot(range(first, last + 1))
    return prepare_samples(frame)


def _apply_logs(X, indices):
    result = X.copy()
    if (result[:, indices] < 0).any():
        raise ValueError("Log-transformed measurements must be nonnegative")
    result[:, indices] = np.log1p(result[:, indices])
    return result


def fit_preprocessor(X_train, log_columns):
    """Fit medians and standardization on training rows, keeping the approved column order."""
    if tuple(X_train.columns) != FEATURES:
        raise ValueError("Expected the approved 28 predictors in their audited order")
    if X_train.isna().all().any():
        raise ValueError("At least one feature has no observed training median")
    indices = [FEATURES.index(name) for name in log_columns]
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(_apply_logs, kw_args={"indices": indices})),
        ("scale", StandardScaler()),
    ])
    return pipeline.fit(X_train)


class PCAProjection(TransformerMixin, BaseEstimator):
    """Project with the training PCA mean and axes using a dense dot product."""

    def __init__(self, k):
        self.k = k

    def fit(self, X, y=None):
        self.pca_ = PCA(n_components=self.k, svd_solver="full", whiten=False).fit(X)
        return self

    def transform(self, X):
        return np.dot(X - self.pca_.mean_, self.pca_.components_.T)


class SCFProjection(TransformerMixin, BaseEstimator):
    """Fit the supervised Euclidean projection with the trace-ratio SCF solver."""

    def __init__(self, k, alpha, tol=1e-10, max_iter=100):
        self.k = k
        self.alpha = alpha
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        A, B = scatter_matrices(X, y, alpha=self.alpha)
        self.result_ = solve_trace_ratio(A, B, self.k, tol=self.tol, max_iter=self.max_iter)
        if not self.result_.converged:
            raise RuntimeError(f"SCF failed to converge for k={self.k}, alpha={self.alpha}")
        return self

    def transform(self, X):
        return np.dot(X, self.result_.basis)


def fit_classifier(X_train, y_train, method, k, alpha, knn, scf):
    """Fit a projection and a common KNN classifier on preprocessed training rows."""
    if method == "Unreduced":
        projection = "passthrough"
    elif method == "PCA":
        projection = PCAProjection(k)
    elif method == "SCF":
        projection = SCFProjection(k, alpha, **scf)
    else:
        raise ValueError(f"Unknown method: {method}")
    pipeline = Pipeline([("projection", projection), ("knn", KNeighborsClassifier(**knn))])
    return pipeline.fit(X_train, y_train)


def score_predictions(y, predictions):
    """Score the fixed low, middle and high classes with true classes on matrix rows."""
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, labels=[0, 1, 2], average="macro", zero_division=0)),
        "confusion": confusion_matrix(y, predictions, labels=[0, 1, 2]).tolist(),
    }
