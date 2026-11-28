"""Run the frozen river noise study and the SCF diagnostics."""

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from .classification import RESULTS
from .experiment_diagnostics import LOCAL_ERROR, MIN_LOCAL_TRANSITIONS, PAPER_GRID, run_diagnostics
from .modeling import METHODS, fit_classifier, fit_preprocessor, load_split, score_predictions

OUT = RESULTS.parent / "noise_sensitivity"
DIMENSIONS = (28, 56, 112, 224, 448)
SEEDS = (0, 1, 2, 3, 4)
METRICS = ("accuracy", "balanced_accuracy", "macro_f1")
TIMINGS = ("fit_seconds", "predict_seconds")


def frozen_settings():
    """Check the validation and test artifacts against the settings used to create them."""
    settings_bytes = (RESULTS / "classification_settings.json").read_bytes()
    settings = json.loads(settings_bytes)
    report = json.loads((RESULTS / "classification_test.json").read_text())
    if report["settings_sha256"] != hashlib.sha256(settings_bytes).hexdigest():
        raise ValueError("The settings differ from those used for the frozen test results")
    if settings["validation_grid_sha256"] != hashlib.sha256(
        (RESULTS / "validation_grid.csv").read_bytes()
    ).hexdigest():
        raise ValueError("The validation grid differs from the frozen settings")
    return settings, report


def river_inputs(settings):
    """Preprocess the frozen training and test rows with training-only statistics."""
    train, test = load_split("Train"), load_split("Test")
    preprocessor = fit_preprocessor(train.X, settings["log_columns"])
    return preprocessor.transform(train.X), preprocessor.transform(test.X), train.y, test.y


def gaussian_features(seed, n_train, n_test, width):
    """Draw separate standard Gaussian matrices, then scale using the training draw."""
    train_seed, test_seed = np.random.SeedSequence(seed).spawn(2)
    train = np.random.default_rng(train_seed).standard_normal((n_train, width))
    test = np.random.default_rng(test_seed).standard_normal((n_test, width))
    scaler = StandardScaler().fit(train)
    return scaler.transform(train), scaler.transform(test)


def append_prefix(X, noise, dimension):
    """Use a prefix of the same Gaussian draw across nested dimensions."""
    width = dimension - X.shape[1]
    if not 0 <= width <= noise.shape[1]:
        raise ValueError("Requested dimension is outside the available predictor range")
    return np.column_stack((X, noise[:, :width]))


def scf_summary(result):
    """Summarize the final certificate and largest downward objective step."""
    final = result.history[-1]
    objectives = [item.objective for item in result.history]
    return {
        "updates": final.iteration, "objective": final.objective, "residual": final.residual,
        "gap": final.spectral_gap, "gap_resolved": bool(final.gap_resolved),
        "orthogonality_error": final.orthogonality_error,
        "top_eigenvalue_sum": final.top_eigenvalue_sum,
        "ratio_error_bound": float(final.ratio_error_bound),
        "largest_objective_drop": max(0.0, -min(np.diff(objectives), default=0.0)),
    }


def noise_study(X_train, X_test, y_train, y_test, settings, frozen_test):
    """Fit and score methods on shared Gaussian prefixes with frozen parameters."""
    rows, diagnostics = [], []
    max_noise = DIMENSIONS[-1] - X_train.shape[1]
    for seed in SEEDS:
        noise_train, noise_test = gaussian_features(seed, len(X_train), len(X_test), max_noise)
        for dimension in DIMENSIONS:
            train = append_prefix(X_train, noise_train, dimension)
            test = append_prefix(X_test, noise_test, dimension)
            for method in METHODS:
                start = perf_counter()
                model = fit_classifier(
                    train, y_train, method, settings["k"], settings["alpha"], settings["knn"], settings["scf"]
                )
                fit_time = perf_counter() - start
                start = perf_counter()
                predictions = model.predict(test)
                predict_time = perf_counter() - start
                scores = score_predictions(y_test, predictions)
                if dimension == X_train.shape[1] and scores != frozen_test["scores"][method]:
                    raise RuntimeError(f"No-noise {method} scores differ from the frozen test results")
                rows.append({
                    "seed": seed, "dimensions": dimension, "method": method,
                    "fit_seconds": fit_time, "predict_seconds": predict_time,
                    **scores, "confusion": json.dumps(scores["confusion"]),
                })
                if method == "SCF":
                    diagnostics.append({
                        "seed": seed, "dimensions": dimension, **scf_summary(model["projection"].result_)
                    })
            print(f"Completed seed {seed}, {dimension} dimensions", flush=True)

    frame = pd.DataFrame(rows)
    summary = frame.groupby(["dimensions", "method"], sort=False)[list(METRICS + TIMINGS)].agg(["mean", "std"])
    summary.columns = [f"{measure}_{stat}" for measure, stat in summary.columns]
    summary["seeds"] = len(SEEDS)
    frame.to_csv(OUT / "noise_runs.csv", index=False)
    summary.to_csv(OUT / "noise_summary.csv")
    pd.DataFrame(diagnostics).to_csv(OUT / "noise_scf_checks.csv", index=False)
    return summary.reset_index()


def write_config(settings, frozen_test):
    """Record the exact run design and numerical environment."""
    config = {
        "settings_sha256": frozen_test["settings_sha256"],
        "frozen_artifact_sha256": {
            name: hashlib.sha256((RESULTS / name).read_bytes()).hexdigest()
            for name in ("classification_settings.json", "classification_test.json", "validation_grid.csv")
        },
        "classification": {key: settings[key] for key in ("k", "alpha", "knn", "scf", "years", "features", "log_columns")},
        "dimensions": DIMENSIONS, "seeds": SEEDS, "gaussian_rng": "NumPy default_rng (PCG64)",
        "gaussian_design": "Independent train/test substreams in that order, standardized on training, nested prefixes",
        "timing": "perf_counter wall seconds. Fit includes projection fit, train transform and classifier fit. "
                  "Predict includes test transform and classifier prediction. Real-data preprocessing is shared and excluded.",
        "seed_sd": "Sample SD across Gaussian draws on the same data (ddof=1)",
        "visualization": {"k": 2, "alpha": settings["alpha"]},
        "river_convergence": {
            "dimensions": [28, 448], "seed_for_448": SEEDS[0], "local_source_error_max": LOCAL_ERROR,
            "min_local_transitions": MIN_LOCAL_TRANSITIONS, "reference": "Brent root of the top-k sum, full eigh at root",
        },
        "example2": {"m": 20, "k": 10, "alpha": PAPER_GRID, "max_iter": 100, "residual_tolerance": 1e-14,
                     "start": "First k coordinate vectors"},
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu": platform.processor(), "numpy": np.__version__, "scipy": scipy.__version__,
        "pandas": pd.__version__, "sklearn": sklearn.__version__, "matplotlib": version("matplotlib"),
        "veclib_maximum_threads": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        "threadpools": [{key: value for key, value in pool.items() if key != "filepath"}
                        for pool in threadpool_info()],
    }
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "noise", "diagnostics"), nargs="?", default="all")
    args = parser.parse_args()
    if args.stage == "diagnostics" and not (OUT / "noise_summary.csv").is_file():
        parser.error("Run the noise stage first or use the all stage.")
    OUT.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with threadpool_limits(limits=1):
        settings, frozen_test = frozen_settings()
        write_config(settings, frozen_test)
        X_train, X_test, y_train, y_test = river_inputs(settings)
        if args.stage in ("all", "noise"):
            noise_study(X_train, X_test, y_train, y_test, settings, frozen_test)
        if args.stage in ("all", "diagnostics"):
            extra, _ = gaussian_features(SEEDS[0], len(X_train), len(X_test), DIMENSIONS[-1] - X_train.shape[1])
            high_dim_train = append_prefix(X_train, extra, DIMENSIONS[-1])
            run_diagnostics(X_train, X_test, y_train, y_test, settings, high_dim_train, RESULTS.parent)
        elif args.stage == "noise":
            print("Noise tables saved. The diagnostics stage renders the figures.", flush=True)
    print(f"{args.stage} stage wall time {perf_counter() - started:.2f} seconds")


if __name__ == "__main__":
    main()
