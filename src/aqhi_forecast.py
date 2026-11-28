"""Validate, freeze and evaluate the six-hour Tuen Mun AQHI forecast."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import eigvalsh
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from . import aqhi_windows as data
from .classification import KNN, SCF
from .experiment_diagnostics import trace_history, verify_reference
from .modeling import fit_classifier, score_predictions
from .scf import scatter_matrices

OUTPUT = Path(__file__).resolve().parents[1] / "results" / "air_quality_forecasting"
DIMENSIONS = (2, 4, 8, 16)
ALPHAS = (0.001, 0.01, 0.1)


def protocol():
    """Methodological decisions fixed independently of the 2024 scores."""
    return {
        "stations": list(data.STATIONS), "target": data.TARGET, "classes": list(data.CLASSES),
        "reporting_years": data.YEARS, "history_hours": data.HISTORY, "lead_hours": data.HORIZON,
        "underlying_average_hours": data.UNDERLYING_HOURS, "minimum_direct_cells": data.MIN_DIRECT,
        "feature_order": "24 lags from t-23 to t, then the listed stations within each lag",
        "eligibility": "Full [t-25,t+6] in one reporting year; direct Tuen Mun at t and t+6.",
        "missing": "Blank, placeholder and asterisked substitutions are missing. Encode 10+ as 11.",
        "preprocess": "Median per station-lag, then mean and population SD. Fit on 2022 only.",
        "model_fit": "Fit on 2022, including after selection. Five uniform Euclidean neighbors.",
        "persistence": "Use the direct Tuen Mun class at origin t.",
        "pca": "Full SVD with centering and no whitening.",
        "scatters": "Divide both by N; add alpha I to within-class scatter.",
        "knn": KNN, "scf": SCF, "dimensions_grid": list(DIMENSIONS), "alpha_grid": list(ALPHAS),
        "selection": "Maximize the mean of PCA and SCF validation macro F1 at common k. "
                     "Exact ties take the smaller k, then the smaller alpha.",
        "audited_snapshot_sha256": data.SNAPSHOT,
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def timed(function, *args):
    start = perf_counter()
    value = function(*args)
    return value, perf_counter() - start


def metrics(y, predictions):
    scores = score_predictions(y, predictions)
    matrix = np.asarray(scores["confusion"])
    support = matrix.sum(axis=1)
    if (support == 0).any():
        raise ValueError("The audited evaluation must contain all three classes")
    return {**scores, "recall": (matrix.diagonal() / support).tolist(),
            "high_predicted": int(matrix[:, 2].sum()),
            "high_precision": float(matrix[2, 2] / max(matrix[:, 2].sum(), 1))}


def select(grid):
    """Give PCA and SCF equal weight; persistence and unreduced KNN have no tuning."""
    pca = grid.loc[grid.method == "PCA"].set_index("dimensions")
    scf = grid.loc[grid.method == "SCF"].set_index(["dimensions", "alpha"])
    choices = [((pca.loc[k, "macro_f1"] + scf.loc[(k, alpha), "macro_f1"]) / 2, k, alpha)
               for k in DIMENSIONS for alpha in ALPHAS]
    mean, k, alpha = max(choices, key=lambda candidate: candidate[0])
    return {"dimensions": k, "alpha": alpha, "mean_validation_macro_f1": float(mean)}


def environment():
    return {"machine": platform.machine(), "platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "thread_limit_requested": 1}


def prepare(train, other):
    prep, fit_s = timed(data.fit_preprocessor, train.X)
    X, train_s = timed(prep.transform, train.X)
    Z, other_s = timed(prep.transform, other.X)
    return X, Z, {"fit_s": fit_s, "transform_train_s": train_s, "transform_evaluation_s": other_s}


def run_candidate(train, X, other, Z, method, k, alpha, *, profile_projection=False):
    """Use the river classifier factory. Split evaluation time at the projection/KNN boundary."""
    timing = {"fit_s": 0.0, "transform_evaluation_s": 0.0}
    model = None
    if method == "Persistence":
        predictions, timing["predict_s"] = timed(data.risk_class, other.current)
    else:
        model, timing["fit_s"] = timed(fit_classifier, X, train.y, method, k, alpha, KNN, SCF)
        coordinates = Z
        if method != "Unreduced":
            projection = model["projection"]
            coordinates, timing["transform_evaluation_s"] = timed(projection.transform, Z)
        predictions, timing["predict_s"] = timed(model["knn"].predict, coordinates)
        if method != "Unreduced" and profile_projection:
            # An independent training-only fit isolates projection cost from the full pipeline fit.
            _, timing["projection_fit_only_repeat_s"] = timed(clone(projection).fit, X, train.y)
    return model, predictions, timing


def candidate_list():
    yield "Persistence", 1, None
    yield "Unreduced", data.WIDTH, None
    for k in DIMENSIONS:
        yield "PCA", k, None
        for alpha in ALPHAS:
            yield "SCF", k, alpha


def validate(out):
    """Read train and validation only. Write settings last to mark the completed freeze."""
    if (out / "settings.json").exists() or (out / "test.json").exists():
        raise FileExistsError("A freeze already exists. Use --output with a fresh AQHI directory.")
    start = perf_counter()
    train, valid = data.load_windows("train"), data.load_windows("validation")
    X, Z, prep_times = prepare(train, valid)
    rows, times, scf_rows = [], [], []
    for method, k, alpha in candidate_list():
        model, pred, timing = run_candidate(train, X, valid, Z, method, k, alpha)
        identity = {"method": method, "dimensions": k, "alpha": alpha}
        scores = metrics(valid.y, pred)
        rows.append({**identity, **scores,
                     "confusion": json.dumps(scores["confusion"]), "recall": json.dumps(scores["recall"])})
        times.append({**identity, **timing})
        if method == "SCF":
            result = model["projection"].result_
            final = result.history[-1]
            scf_rows.append({**identity, "stop": result.stop_reason, "updates": final.iteration,
                             "objective": final.objective, "residual": final.residual,
                             "gap": final.spectral_gap, "gap_resolved": final.gap_resolved,
                             "orthogonality_error": final.orthogonality_error,
                             "top_eigenvalue_sum": final.top_eigenvalue_sum})
    out.mkdir(parents=True, exist_ok=True)
    grid = pd.DataFrame(rows)
    grid_path = out / "validation_grid.csv"
    grid.to_csv(grid_path, index=False)
    pd.DataFrame(times).to_csv(out / "validation_timings.csv", index=False)
    pd.DataFrame(scf_rows).to_csv(out / "validation_scf.csv", index=False)
    settings = {"protocol": protocol(), "selected": select(grid),
                "train": train.summary(), "validation": valid.summary(),
                "train_validation_sha256": data.snapshot_digest([2022, 2023]),
                "validation_grid_sha256": digest(grid_path)}
    save_json(out / "validation_runtime.json", {"environment": environment(),
              "preprocessing": prep_times, "elapsed_s": perf_counter() - start})
    path = out / "settings.json"
    save_json(path, settings)
    print(f"Froze {len(grid)} validation rows. {settings['selected']}. SHA-256 {digest(path)}")


def frozen_settings(out):
    """Check that settings, protocol, validation scores and selected grid point agree."""
    path = out / "settings.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    grid = out / "validation_grid.csv"
    if (settings["protocol"] != protocol() or digest(grid) != settings["validation_grid_sha256"]
            or select(pd.read_csv(grid, float_precision="round_trip")) != settings["selected"]
            or data.snapshot_digest([2022, 2023]) != settings["train_validation_sha256"]):
        raise ValueError("AQHI protocol, validation artifacts or source snapshot differ from the freeze")
    return settings, digest(path)


def reference_check(X, y, projection, out):
    """Compare the already-fitted training basis with a separate scalar-root solution."""
    result = projection.result_
    A, B = scatter_matrices(X, y, alpha=projection.alpha)
    basis, reference = verify_reference(A, B, projection.k)
    history = trace_history(result, B, basis, reference)
    final = history.iloc[-1]
    if (abs(result.objective - reference["root"]) > SCF["tol"] * max(1, abs(reference["root"]))
            or (reference["gap_resolved"] and final.subspace_error > 1e-7)
            or history.objective.diff().min() < -1e-12):
        raise RuntimeError("Selected SCF solution failed the independent optimum or progression check")
    history.to_csv(out / "selected_scf_history.csv", index=False)
    return {**reference, "min_eigenvalue_B": float(eigvalsh(B, subset_by_index=(0, 0))[0]),
            "updates": int(final.iteration), "final_objective": result.objective,
            "normalized_residual": final.residual, "final_subspace_error": final.subspace_error,
            "orthogonality_error": final.orthogonality_error, "scf_top_eigenvalue_sum": final.top_eigenvalue_sum}


def evaluate(out):
    """Load the freeze before accessing 2024. Train all fitted methods on 2022 only."""
    if (out / "test.json").exists():
        raise FileExistsError("Held-out evaluation already exists. Use a fresh --output for reproduction.")
    start = perf_counter()
    settings, settings_hash = frozen_settings(out)
    if data.snapshot_digest(data.YEARS.values()) != data.SNAPSHOT:
        raise ValueError("Monthly archive differs from the approved feasibility snapshot")
    k, alpha = settings["selected"]["dimensions"], settings["selected"]["alpha"]
    train, test = data.load_windows("train"), data.load_windows("test")
    X, Z, prep_times = prepare(train, test)
    predictions = pd.DataFrame({"target_time": test.origins + data.HORIZON * data.HOUR,
                                "actual": test.y}, index=test.origins.rename("origin"))
    current_high = data.risk_class(test.current) == 2
    scores, times = {}, {}
    candidates = [("Persistence", 1, None), ("Unreduced", data.WIDTH, None),
                  ("PCA", k, None), ("SCF", k, alpha)]
    for method, width, regularizer in candidates:
        model, pred, timing = run_candidate(train, X, test, Z, method, width, regularizer,
                                            profile_projection=True)
        scores[method] = metrics(test.y, pred)
        for name, mask in [("new_high", ~current_high), ("continued_high", current_high)]:
            true_high = (test.y == 2) & mask
            scores[method][name] = {"correct": int(((pred == 2) & true_high).sum()),
                                    "support": int(true_high.sum())}
        times[method] = timing
        predictions[method] = pred
        if method == "PCA":
            pca_variance = float(model["projection"].pca_.explained_variance_ratio_.sum())
        if method == "SCF":
            diagnostic = reference_check(X, train.y, model["projection"], out)
    predictions.to_csv(out / "test_predictions.csv", index=True)
    report = {"settings_sha256": settings_hash, "selected": settings["selected"],
              "test": test.summary(), "scores": scores, "timings": times, "preprocessing": prep_times,
              "pca_training_explained_variance": pca_variance, "training_scf": diagnostic,
              "environment": environment(), "elapsed_s": perf_counter() - start}
    save_json(out / "test.json", report)
    print(pd.DataFrame(scores).T[["accuracy", "balanced_accuracy", "macro_f1", "recall"]].to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "test", "figures"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "validate":
            validate(args.output)
        elif args.stage == "test":
            evaluate(args.output)
        else:
            from .aqhi_figures import figures
            figures(args.output)


if __name__ == "__main__":
    main()
