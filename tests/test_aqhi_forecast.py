"""AQHI clock, feature, selection and fitting checks independent of the archive."""

import json

import numpy as np
import pandas as pd
import pytest

from src import aqhi_forecast as forecast
from src import aqhi_windows as data
from src import audit_aqhi
from src.modeling import fit_classifier


def block(start="2022-01-01 01:00", n=70):
    clock = pd.date_range(start, periods=n, freq="h", tz=data.ZONE)
    values = ((np.arange(n)[:, None] + np.arange(16)[None, :]) % 11 + 1).astype(float)
    return pd.DataFrame(values, index=clock, columns=data.STATIONS)


def test_archive_substitutions_hour24_and_absent_hour(tmp_path, monkeypatch):
    for month in range(1, 13):
        (tmp_path / f"2022{month:02d}_Eng.csv").write_text(
            f"Intro\nDate,Hour,Tuen Mun,Tap Mun\n2022-{month:02d}-01,1,10+,4*\n"
            ",2,-*,*\n,24,7,5\n,Daily Max,10+,5\n", encoding="utf-8")
    monkeypatch.setattr(audit_aqhi, "RAW", tmp_path)
    wide = audit_aqhi.split(2022)
    assert len(wide) == 8760
    assert wide.iloc[0, 0] == 11 and pd.isna(wide.iloc[0, 1])
    assert wide.iloc[1:23].isna().all().all()
    assert wide.iloc[23].tolist() == [7, 5]


def test_lag_order_future_labels_and_temporal_separation():
    wide = block()
    w = data.build_windows(wide.loc[:, list(reversed(data.STATIONS))])
    assert len(w.y) == len(wide) - 31
    assert w.origins[0] - 25 * data.HOUR == wide.index[0]
    assert w.origins[-1] + 6 * data.HOUR == wide.index[-1]
    np.testing.assert_array_equal(w.X[0], wide.iloc[2:26].to_numpy().flatten())
    assert w.current[0] == wide["Tuen Mun"].iloc[25]
    assert w.y[0] == data.risk_class(wide["Tuen Mun"].iloc[31])
    later = block(wide.index[-1] + data.HOUR)
    next_origins = data.build_windows(later).origins
    assert next_origins[0] - 25 * data.HOUR > w.origins[-1] + 6 * data.HOUR


def test_future_mutation_cannot_change_features_or_persistence():
    wide = block()
    wide.loc[wide.index[31], "Tuen Mun"] = 3
    before = data.build_windows(wide)
    wide.iloc[26:] = 10
    after = data.build_windows(wide)
    np.testing.assert_array_equal(before.X[0], after.X[0])
    assert before.current[0] == after.current[0]
    assert (before.y[0], after.y[0]) == (0, 2)


def test_missingness_threshold_and_required_direct_readings():
    wide = block(n=32)  # exactly one temporally admissible origin
    wide.iloc[2:4, :] = np.nan
    wide.iloc[4, :6] = np.nan
    keep = data.build_windows(wide)
    assert len(keep.y) == 1 and np.isfinite(keep.X).sum() == 346
    extra = wide.copy()
    extra.iloc[4, 6] = np.nan
    assert len(data.build_windows(extra).y) == 0
    for t in [25, 31]:
        missing_target = wide.copy()
        missing_target.loc[wide.index[t], data.TARGET] = np.nan
        assert len(data.build_windows(missing_target).y) == 0


def test_clock_gaps_and_class_boundaries():
    wide = block()
    with pytest.raises(ValueError, match="clock"):
        data.build_windows(wide.drop(wide.index[45]))
    np.testing.assert_array_equal(data.risk_class([1, 3, 4, 6, 7, 10, 11]), [0, 0, 1, 1, 2, 2, 2])
    with pytest.raises(ValueError, match="direct"):
        data.risk_class([np.nan])


def test_station_lag_imputation_and_scaling_take_training_values_only():
    X = np.tile(np.arange(1, 5)[:, None], (1, data.WIDTH)).astype(float)
    X[:, 1] = [np.nan, 5, 7, 9]
    prep = data.fit_preprocessor(X)
    other = np.full((3, data.WIDTH), 11.0)
    other[0, 1] = np.nan
    result = prep.transform(other)
    assert prep[0].statistics_[:2].tolist() == [2.5, 7.0]
    np.testing.assert_allclose(prep[1].mean_[:2], [2.5, 7])
    assert result[0, 1] == 0
    assert result[0, 0] == pytest.approx((11 - 2.5) / np.std([1, 2, 3, 4]))


def test_common_k_macro_f1_and_ties():
    rows = [{"method": m, "dimensions": k, "alpha": a, "macro_f1": 0.4}
            for m, k, a in forecast.candidate_list()]
    grid = pd.DataFrame(rows)
    assert forecast.select(grid)["dimensions"] == 2
    assert forecast.select(grid)["alpha"] == 0.001
    grid.loc[(grid.method == "PCA") & (grid.dimensions == 4), "macro_f1"] = 0.7
    grid.loc[(grid.method == "SCF") & (grid.dimensions == 4) & (grid.alpha == 0.01), "macro_f1"] = 0.6
    grid.loc[(grid.method == "SCF") & (grid.dimensions == 8), "macro_f1"] = 0.8
    assert forecast.select(grid) == {"dimensions": 4, "alpha": 0.01, "mean_validation_macro_f1": (0.7+0.6)/2}


def test_stage_access_and_incomplete_freeze(tmp_path, monkeypatch):
    opened = []

    def watch(name):
        opened.append(name)
        if name == "validation":
            raise LookupError("reached validation")

    monkeypatch.setattr(data, "load_windows", watch)
    with pytest.raises(LookupError, match="validation"):
        forecast.validate(tmp_path)
    assert opened == ["train", "validation"]
    opened.clear()
    with pytest.raises(FileNotFoundError):
        forecast.evaluate(tmp_path)
    (tmp_path / "settings.json").write_text(json.dumps({"protocol": {}}))
    with pytest.raises(ValueError, match="freeze"):
        forecast.evaluate(tmp_path)
    assert not opened
    with pytest.raises(FileExistsError):
        forecast.validate(tmp_path)


@pytest.mark.parametrize("method", ["Persistence", "Unreduced", "PCA", "SCF"])
def test_timed_prediction_matches_tested_pipeline(method):
    rng = np.random.default_rng(42)
    X, Z = rng.normal(size=(36, 9)), rng.normal(size=(7, 9))
    train = data.Windows(pd.DatetimeIndex([]), X, np.arange(36) % 3, np.ones(36))
    other = data.Windows(pd.DatetimeIndex([]), Z, np.arange(7) % 3, np.arange(1, 8))
    _, pred, times = forecast.run_candidate(train, X, other, Z, method, 2, 0.01)
    expected = (data.risk_class(other.current) if method == "Persistence" else
                fit_classifier(X, train.y, method, 2, 0.01, forecast.KNN, forecast.SCF).predict(Z))
    np.testing.assert_array_equal(pred, expected)
    assert min(times.values()) >= 0


def test_archived_forecast_against_hourly_clock_and_counts():
    """Independently rebuild the test mask, labels, persistence and score counts."""
    if not (audit_aqhi.RAW / "202401_Eng.csv").exists():
        pytest.skip("Local official AQHI snapshot is required for this integration check")
    out = forecast.OUTPUT
    saved = pd.read_csv(out / "test_predictions.csv", parse_dates=["origin", "target_time"])
    report = json.loads((out / "test.json").read_text())
    assert report["settings_sha256"] == forecast.digest(out / "settings.json")
    wide = audit_aqhi.split(2024)
    dates = wide.index
    tm = wide[data.TARGET]
    future = tm.shift(-6)
    covered = wide[list(data.STATIONS)].count(axis=1).rolling(24).sum()
    ok = ((dates >= dates[0] + 25 * data.HOUR) & (dates <= dates[-1] - 6 * data.HOUR)
          & tm.notna() & future.notna() & (covered >= 346))
    assert (saved.origin == dates[ok]).all()
    assert (saved.target_time == dates[ok] + 6 * data.HOUR).all()
    for name, series in [("actual", future), ("Persistence", tm)]:
        observed = pd.cut(series[ok], [0, 3, 6, 11], labels=False)
        np.testing.assert_array_equal(saved[name], observed)
    for method, scores in report["scores"].items():
        cm = pd.crosstab(saved.actual, saved[method]).to_numpy()
        np.testing.assert_array_equal(scores["confusion"], cm)
        np.testing.assert_array_equal(cm.sum(axis=1), [4954, 3019, 209])
        recall = cm.diagonal() / cm.sum(axis=1)
        np.testing.assert_allclose(scores["recall"], recall)
        assert scores["accuracy"] == pytest.approx(cm.trace() / cm.sum())
        assert scores["balanced_accuracy"] == pytest.approx(recall.mean())
        assert scores["macro_f1"] == pytest.approx((2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean())
        assert scores["high_precision"] == pytest.approx(cm[2, 2] / cm[:, 2].sum())
        for group, mask in [("new_high", saved.Persistence < 2), ("continued_high", saved.Persistence == 2)]:
            actual_high = mask & (saved.actual == 2)
            assert scores[group]["support"] == actual_high.sum()
            assert scores[group]["correct"] == (actual_high & (saved[method] == 2)).sum()
