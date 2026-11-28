"""Check the data boundary and verify the fits used by the classification commands."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from src import classification, modeling
from src.audit_data import FAECAL_COLIFORMS, METADATA, TARGET
from src.scf import scatter_matrices, solve_trace_ratio


def test_boundaries_half_limits_and_predictor_allowlist():
    targets = ["<100", "1000", "1001", "10000", "10001", "<5000", "null", "ND", ">=100", "-1"]
    frame = pd.DataFrame("2", index=range(len(targets)), columns=modeling.FEATURES)
    first = modeling.FEATURES[0]
    frame[first] = ["<2", "<3.7", "null", "", "0", "1", "1", "1", "1", "1"]
    frame["Station"] = "one"
    frame["Dates"] = [f"2023-01-{day:02d}" for day in range(1, len(targets) + 1)]
    frame[TARGET] = targets
    frame[FAECAL_COLIFORMS] = frame["target_copy"] = targets
    data = modeling.prepare_samples(frame.iloc[::-1])
    assert list(data.X.columns) == list(modeling.FEATURES)
    assert len(set(data.X.columns)) == 28
    assert not set(data.X.columns).intersection([*METADATA, TARGET, FAECAL_COLIFORMS, "target_copy"])
    assert data.X.index.equals(data.y.index)
    assert data.y.tolist() == [0, 0, 1, 1, 2]
    assert_allclose(data.X[first], [1.0, 1.85, np.nan, np.nan, 0], equal_nan=True)
    assert data.exclusions == {"missing_target": 1, "invalid_or_ambiguous_target": 4}


@pytest.mark.parametrize("name,years", [
    ("Train", list(range(2015, 2023))), ("Validation", [2023]), ("Test", [2024, 2025]),
])
def test_split_loads_only_its_own_source_files(monkeypatch, name, years):
    def load(requested):
        assert list(requested) == years
        return "frame", []
    monkeypatch.setattr(modeling, "load_snapshot", load)
    monkeypatch.setattr(modeling, "prepare_samples", lambda frame: frame)
    assert modeling.load_split(name) == "frame"


def test_imputation_logs_and_scaling_use_only_training_statistics():
    train_values = np.arange(4 * 28, dtype=float).reshape(4, 28)
    train_values[0, 0] = np.nan
    train = pd.DataFrame(train_values, columns=modeling.FEATURES)
    held_out = pd.DataFrame(10000.0, index=[0, 1], columns=modeling.FEATURES)
    held_out.iloc[1, 0] = np.nan
    logs = modeling.LOG_COLUMNS["chemistry"]
    pre = modeling.fit_preprocessor(train, logs)

    median = np.nanmedian(train_values, axis=0)
    expected_train = train.fillna(pd.Series(median, index=train.columns))
    expected_test = held_out.fillna(pd.Series(median, index=train.columns))
    for frame in (expected_train, expected_test):
        frame[list(logs)] = np.log1p(frame[list(logs)])
    assert_allclose(pre["impute"].statistics_, median)
    assert_allclose(pre.transform(held_out), (expected_test - expected_train.mean()) / expected_train.std(ddof=0))
    assert_allclose(pre["scale"].mean_, expected_train.mean())
    assert_allclose(pre["scale"].scale_, expected_train.std(ddof=0))
    assert_allclose(pre.transform(train).mean(axis=0), 0, atol=1e-14)
    with pytest.raises(ValueError, match="approved"):
        modeling.fit_preprocessor(train.assign(target_copy=9), logs)


def make_samples(seed, count):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.lognormal(size=(count, 28)), columns=modeling.FEATURES)
    y = pd.Series(np.arange(count) % 3)
    return modeling.Samples(X, y, {})


def test_projection_fits_use_training_geometry_and_training_labels():
    train = make_samples(51, 60)
    holdout = make_samples(29, 9)
    pre = modeling.fit_preprocessor(train.X, ())
    X = pre.transform(train.X)
    future = pre.transform(holdout.X)
    for method in modeling.METHODS:
        clf = modeling.fit_classifier(X, train.y, method, 2, 0.1, classification.KNN, classification.SCF)
        pred = clf.predict(future)
        assert len(pred) == len(future)
        assert clf["knn"].n_samples_fit_ == len(X)
        assert clf["knn"].n_neighbors == 5
        if method == "PCA":
            _, _, vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
            axes = clf["projection"].pca_.components_
            assert_allclose(np.dot(axes.T, axes), np.dot(vt[:2].T, vt[:2]), atol=1e-12)
        if method == "SCF":
            A, B = scatter_matrices(X, train.y, alpha=0.1)
            reference = solve_trace_ratio(A, B, 2).basis
            axes = clf["projection"].result_.basis
            assert_allclose(np.dot(axes, axes.T), np.dot(reference, reference.T), atol=1e-12)


def test_freeze_and_test_stages_isolate_all_fits(monkeypatch, tmp_path):
    train = make_samples(1, 60)
    val = make_samples(2, 15)
    test = make_samples(3, 18)
    test.X += 500
    sets = {"Train": train, "Validation": val, "Test": test}
    reads = []
    train_matrix = modeling.fit_preprocessor(train.X, ()).transform(train.X)

    def load(name):
        reads.append(name)
        return sets[name]

    def fit_preprocessor(X, columns):
        assert X is train.X
        return modeling.fit_preprocessor(X, columns)

    def fit_classifier(X, y, *args):
        assert_allclose(X, train_matrix)
        assert_array_equal(y, train.y)
        return modeling.fit_classifier(X, y, *args)

    monkeypatch.setattr(classification, "load_split", load)
    monkeypatch.setattr(classification, "fit_preprocessor", fit_preprocessor)
    monkeypatch.setattr(classification, "fit_classifier", fit_classifier)
    monkeypatch.setattr(classification, "LOG_COLUMNS", {"raw": ()})
    monkeypatch.setattr(classification, "DIMENSIONS", (1, 2))
    monkeypatch.setattr(classification, "ALPHAS", (0.1,))
    with pytest.raises(FileNotFoundError):
        classification.evaluate(tmp_path)
    assert reads == []

    classification.validate(tmp_path)
    assert reads == ["Train", "Validation"]
    frozen = (tmp_path / "classification_settings.json").read_bytes()
    settings = json.loads(frozen)
    grid = pd.read_csv(tmp_path / "validation_grid.csv")
    joint_scores = []
    for k in [1, 2]:
        joint = grid[(grid.method == "Unreduced") | (grid.dimensions == k)]
        joint_scores.append(joint.macro_f1.mean())
    assert settings["mean_validation_macro_f1"] == pytest.approx(max(joint_scores))
    assert settings["k"] == 1 + np.argmax(joint_scores)
    reads.clear()
    classification.evaluate(tmp_path)
    assert reads == ["Train", "Test"]
    results = json.loads((tmp_path / "classification_test.json").read_text())
    assert results["settings_sha256"] == hashlib.sha256(frozen).hexdigest()
    for metrics in results["scores"].values():
        assert_array_equal(np.sum(metrics["confusion"], axis=1), np.bincount(test.y))
