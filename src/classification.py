"""Select river settings on validation and score the held-out years."""

import argparse
import hashlib
import json

import pandas as pd

from .audit_data import CLASSES, SPLITS
from .download_data import ROOT
from .modeling import (
    FEATURES, LOG_COLUMNS, METHODS, fit_classifier, fit_preprocessor, load_split, score_predictions,
)


RESULTS = ROOT / "results" / "river_classification"
DIMENSIONS = (1, 2, 4, 8)
ALPHAS = (0.001, 0.01, 0.1, 1.0)
KNN = {"n_neighbors": 5, "weights": "uniform", "metric": "euclidean", "algorithm": "kd_tree", "n_jobs": 1}
SCF = {"tol": 1e-10, "max_iter": 100}


def _write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compare_validation(train, validation):
    """Score each distinct candidate once, using training fits and validation labels."""
    rows = []
    best_mean = -1.0
    best = None
    for log_mode, columns in LOG_COLUMNS.items():
        preprocessor = fit_preprocessor(train.X, columns)
        X_train = preprocessor.transform(train.X)
        X_val = preprocessor.transform(validation.X)

        def score(method, k, alpha=None):
            model = fit_classifier(X_train, train.y, method, k, alpha, KNN, SCF)
            metrics = score_predictions(validation.y, model.predict(X_val))
            rows.append({"log_mode": log_mode, "method": method, "dimensions": k,
                         "alpha": alpha, **metrics})
            return metrics

        baseline = score("Unreduced", X_train.shape[1])
        for k in DIMENSIONS:
            pca = score("PCA", k)
            for alpha in ALPHAS:
                scf = score("SCF", k, alpha)
                scores = dict(zip(METHODS, (baseline, pca, scf)))
                mean = sum(result["macro_f1"] for result in scores.values()) / len(METHODS)
                # Exact ties keep the first setting in the declared grid order.
                if mean > best_mean:
                    best_mean = mean
                    best = {"log_mode": log_mode, "log_columns": list(columns), "k": k, "alpha": alpha,
                            "mean_validation_macro_f1": mean, "validation_scores": scores}
    return pd.DataFrame(rows), best


def validate(output=RESULTS):
    """Read training and validation only and persist the settings for evaluation."""
    train, validation = load_split("Train"), load_split("Validation")
    grid, best = compare_validation(train, validation)
    output.mkdir(parents=True, exist_ok=True)
    grid_path = output / "validation_grid.csv"
    grid.to_csv(grid_path, index=False)
    settings = {
        "features": list(FEATURES), "classes": CLASSES[:3], "years": SPLITS,
        "censoring": "Half the row-specific upper bound for predictors. Assign a target only if its class is definite.",
        "preprocessing": "Training median, selected log1p in native units, training mean and population SD.",
        "fit_period": "Train", "pca": "Full SVD, centered, no whitening",
        "scatter": "Both scatters divided by the training row count. Add alpha times identity to within-class scatter.",
        "representation": "Euclidean KNN on standardized predictors or their projected coordinates with no further scaling.",
        "row_order": "Sort by station and sampling date within each split.",
        "knn": KNN, "scf": SCF, "dimensions_grid": DIMENSIONS, "alpha_grid": ALPHAS,
        "log_grid": LOG_COLUMNS,
        "selection": "Maximize mean validation macro F1 across the three methods with shared log mode and reduced dimension. Exact ties follow log, dimension and alpha grid order.",
        "sample_counts": {"Train": train.counts(), "Validation": validation.counts()},
        "validation_grid_sha256": hashlib.sha256(grid_path.read_bytes()).hexdigest(),
        **best,
    }
    _write_json(output / "classification_settings.json", settings)
    print(f"Saved {len(grid)} validation results. Selected {best['log_mode']}, k={best['k']}, alpha={best['alpha']}.")
    print(pd.DataFrame(best["validation_scores"]).T.drop(columns="confusion").to_string())


def evaluate(output=RESULTS):
    """Fit the frozen configurations on training only and score the common test rows."""
    settings_bytes = (output / "classification_settings.json").read_bytes()
    settings = json.loads(settings_bytes)
    if (settings["features"] != list(FEATURES) or settings["classes"] != CLASSES[:3]
            or settings["years"] != {name: list(years) for name, years in SPLITS.items()}):
        raise ValueError("The frozen feature, class or split definition differs from the current code")
    train = load_split("Train")
    preprocessor = fit_preprocessor(train.X, settings["log_columns"])
    X_train = preprocessor.transform(train.X)
    models = {method: fit_classifier(
        X_train, train.y, method, settings["k"], settings["alpha"], settings["knn"], settings["scf"]
    ) for method in METHODS}

    test = load_split("Test")
    X_test = preprocessor.transform(test.X)
    scores = {method: score_predictions(test.y, model.predict(X_test)) for method, model in models.items()}
    final = models["SCF"]["projection"].result_.history[-1]
    _write_json(output / "classification_test.json", {
        "settings_sha256": hashlib.sha256(settings_bytes).hexdigest(), "classes": settings["classes"],
        "sample_counts": test.counts(), "scores": scores, "training_scf": {
            "updates": final.iteration, "objective": final.objective, "normalized_residual": final.residual,
            "orthogonality_error": final.orthogonality_error, "spectral_gap": final.spectral_gap,
            "top_eigenvalue_sum": final.top_eigenvalue_sum,
        },
    })
    print(pd.DataFrame(scores).T.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "test"))
    args = parser.parse_args()
    if args.stage == "validate":
        validate()
    else:
        evaluate()


if __name__ == "__main__":
    main()
