"""Independent SCF reference solutions and figures for the river experiments."""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.optimize import brentq

from .modeling import PCAProjection, SCFProjection
from .scf import scatter_matrices, solve_trace_ratio, subspace_distance, trace_ratio

EPS = np.finfo(float).eps
LOCAL_ERROR = 0.1
MIN_LOCAL_TRANSITIONS = 3
PAPER_GRID = tuple(range(0, 21, 2))
COLORS = {"Unreduced": "#373e4b", "PCA": "#2664a0", "SCF": "#b64826"}


def verify_reference(A, B, k):
    """Bracket the optimum using generalized eigenvalues and solve the Ky Fan sum root."""
    generalized = linalg.eigvalsh(A, B)
    margin = max(1.0, abs(generalized[0]), abs(generalized[-1]))

    def top_sum(ratio):
        return linalg.eigvalsh(A - ratio * B, subset_by_index=(len(A) - k, len(A) - 1)).sum()

    root = brentq(top_sum, generalized[0] - margin, generalized[-1] + margin, xtol=EPS, rtol=8 * EPS)
    H = A - root * B
    eigenvalues, eigenvectors = linalg.eigh(H, driver="evd")
    basis = eigenvectors[:, -k:]
    gap = eigenvalues[-k] - eigenvalues[-k - 1]
    scale = linalg.norm(A, 2) + abs(root) * linalg.norm(B, 2)
    certificate = eigenvalues[-k:].sum()
    objective = trace_ratio(A, B, basis)
    residual = linalg.norm(H.dot(basis) - basis * eigenvalues[-k:], ord="fro")
    orthogonality = linalg.norm(basis.T.dot(basis) - np.eye(k), ord="fro")
    if (abs(certificate) > 100 * EPS * k * scale or residual > 100 * EPS * np.sqrt(k) * scale
            or orthogonality > 100 * EPS * k
            or abs(objective - root) > 100 * EPS * max(1.0, abs(root))):
        raise RuntimeError("Independent root failed its eigenpair or trace-ratio checks")
    return basis, {
        "root": root, "gap": gap, "gap_resolved": bool(gap > 20 * EPS * scale),
        "scale": scale, "top_eigenvalue_sum": certificate,
        "reference_residual": residual, "reference_orthogonality_error": orthogonality,
    }


def trace_history(result, B, basis, reference):
    """Measure spectral projector error and flag resolved local quadratic ratios."""
    errors = [subspace_distance(basis, item.basis) for item in result.history]
    root, gap = reference["root"], reference["gap"]
    # A conservative floor based on perturbation scale / gap and numerical
    # agreement between the independent reference and the terminal SCF basis.
    error_floor = np.inf
    if reference["gap_resolved"]:
        error_floor = max(100 * EPS, 20 * EPS * reference["scale"] / gap, 10 * errors[-1])
    B_basis = B.dot(basis)
    coupling = linalg.norm(B_basis - basis.dot(basis.T.dot(B_basis)), 2)
    rows = []
    for i, (item, error) in enumerate(zip(result.history, errors)):
        next_error = errors[i + 1] if i + 1 < len(errors) else np.nan
        usable = error_floor < next_error < error <= LOCAL_ERROR
        ratio_gap = abs(item.objective - root)
        rows.append({
            "iteration": item.iteration, "objective": item.objective,
            "residual": item.residual, "spectral_gap": item.spectral_gap,
            "orthogonality_error": item.orthogonality_error, "top_eigenvalue_sum": item.top_eigenvalue_sum,
            "subspace_step": item.subspace_step, "subspace_error": error, "error_floor": error_floor,
            "quadratic_ratio": next_error / error**2 if usable else np.nan,
            "coupling_estimate_over_gap": (
                coupling * ratio_gap / (error**2 * gap)
                if usable and ratio_gap > 20 * EPS * max(1.0, abs(root)) else np.nan
            ),
        })
    return pd.DataFrame(rows)


def analyze_scf(A, B, k, options, *, paper=False):
    """Run SCF and independently verify its objective and selected eigenspace."""
    start = perf_counter()
    result = solve_trace_ratio(A, B, k, **options, residual_only=paper)
    solve_seconds = perf_counter() - start
    basis, reference = verify_reference(A, B, k)
    final = result.history[-1]
    distance = subspace_distance(basis, result.basis)
    objectives = np.array([item.objective for item in result.history])
    if (not result.converged or final.residual > options["tol"]
            or np.min(np.diff(objectives), initial=0.0) < -100 * EPS * max(1.0, abs(reference["root"]))
            or final.orthogonality_error > 100 * EPS * k
            or abs(final.top_eigenvalue_sum) > 1000 * EPS * k * reference["scale"]
            or abs(result.objective - reference["root"]) > options["tol"] * max(1.0, abs(reference["root"]))
            or (reference["gap_resolved"] and distance > 1e-8)):
        raise RuntimeError("SCF failed the final convergence checks")
    reference.update({
        "final_subspace_error": distance, "updates": final.iteration, "scf_seconds": solve_seconds,
        "min_eigenvalue_B": linalg.eigvalsh(B, subset_by_index=(0, 0))[0],
    })
    history = trace_history(result, B, basis, reference)
    return result, history, reference


def example2_matrices(m, alpha):
    """Construct the Householder matrix example and shifted 2D Dirichlet Laplacian."""
    n = m * m
    Z = np.eye(n) - 2.0 / n
    A = (Z * np.arange(1, n + 1)).dot(Z)
    L = 2 * np.eye(m) - np.eye(m, k=-1) - np.eye(m, k=1)
    B = np.kron(np.eye(m), L) + np.kron(L, np.eye(m)) + alpha * np.eye(n)
    return A, B


def reproduce_example2(out):
    """Run Section 5.2 at all paper regularizations with Eq. (4.1) stopping."""
    histories, references = [], []
    for alpha in PAPER_GRID:
        A, B = example2_matrices(20, alpha)
        result, history, reference = analyze_scf(A, B, 10, {"tol": 1e-14, "max_iter": 100}, paper=True)
        # Figure 2 used the terminal SCF iterate as the reference. Also report
        # the independent reference above to check that this approximation is close.
        terminal = {**reference, "root": result.objective, "gap": result.history[-1].spectral_gap}
        paper_history = trace_history(result, B, result.basis, terminal)
        history["paper_subspace_error"] = paper_history["subspace_error"]
        history["paper_quadratic_ratio"] = paper_history["quadratic_ratio"]
        history["paper_coupling_estimate_over_gap"] = paper_history["coupling_estimate_over_gap"]
        # Retain the same independently verified error floor for the paper-reference ratios.
        stable = (history["paper_subspace_error"].gt(history["error_floor"])
                  & history["paper_subspace_error"].shift(-1).gt(history["error_floor"]))
        columns = ["paper_quadratic_ratio", "paper_coupling_estimate_over_gap"]
        history.loc[~stable, columns] = np.nan
        candidates = history.dropna(subset=columns)
        chosen = candidates.iloc[-1] if not candidates.empty else None
        histories.append(history.assign(alpha=alpha))
        references.append({
            "alpha": alpha, **reference, "eligible_transitions": len(candidates),
            "source_iteration": chosen["iteration"] if chosen is not None else np.nan,
            "observed_coefficient": chosen["paper_quadratic_ratio"] if chosen is not None else np.nan,
            "coupling_estimate": chosen["paper_coupling_estimate_over_gap"] if chosen is not None else np.nan,
        })
        print(f"Verified paper Example 2, alpha={alpha}", flush=True)
    pd.concat(histories, ignore_index=True).to_csv(out / "example2_history.csv", index=False)
    summary = pd.DataFrame(references)
    summary.to_csv(out / "example2_coefficients.csv", index=False)
    return summary


def plot_embeddings(plt, X_train, X_test, y_train, y_test, settings, out):
    """Fit two display-only projections and plot the same held-out rows with shared scales."""
    pca = PCAProjection(2).fit(X_train).transform(X_test)
    scf = SCFProjection(2, settings["alpha"], **settings["scf"]).fit(X_train, y_train).transform(X_test)
    frame = pd.DataFrame({
        "class": y_test.to_numpy(), "PCA_1": pca[:, 0], "PCA_2": pca[:, 1],
        "SCF_1": scf[:, 0], "SCF_2": scf[:, 1],
    }, index=y_test.index)
    frame.to_csv(out / "heldout_embeddings.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.8), sharex=True, sharey=True, layout="constrained")
    labels = ("≤ 1,000", "1,001–10,000", "> 10,000")
    markers = (("o", "#2267a0"), ("s", "#ae5405"), ("^", "#168b73"))
    for axis, coordinates, name in zip(axes, (pca, scf), ("PCA", "SCF")):
        for group, (marker, color) in enumerate(markers):
            rows = coordinates[y_test == group]
            axis.scatter(*rows.T, marker=marker, color=color, s=11, alpha=0.42, linewidths=0,
                         label=f"{labels[group]}  (n={len(rows):,})")
        axis.set(title=name, xlabel=f"{name} coordinate 1", ylabel=f"{name} coordinate 2")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.18)
    axes[0].legend(title="E. coli counts per 100 mL", loc="lower left", fontsize=8, framealpha=0.95)
    fig.suptitle("Held-out river samples, 2024–2025 · two training-fitted coordinates")
    fig.savefig(out / "river_embeddings.png", dpi=190)
    plt.close(fig)


def plot_noise(plt, summary, out):
    """Plot all three held-out metrics with dispersion across paired noise draws."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, layout="constrained")
    for axis, (metric, label) in zip(axes, (
        ("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro F1")
    )):
        for method, group in summary.groupby("method", sort=False):
            axis.errorbar(group["dimensions"], group[f"{metric}_mean"], yerr=group[f"{metric}_std"],
                          color=COLORS[method], marker="o", capsize=3, markersize=4, label=method)
        dims = summary["dimensions"].unique()
        axis.set(xscale="log", xticks=dims, xticklabels=dims, title=label, xlabel="Input dimensions")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean ± 1 SD across Gaussian draws")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Held-out river classification with appended Gaussian predictors")
    fig.savefig(out / "river_noise_sensitivity.png", dpi=190)
    plt.close(fig)


def plot_convergence(plt, histories, out):
    """Show the objective and numerical diagnostics for the two preselected river fits."""
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4), layout="constrained")
    quantities = (
        ("objective", "Trace ratio", False), ("residual", "Normalized residual", True),
        ("spectral_gap", "Top-eight eigengap", True), ("subspace_error", "Spectral projector distance", True),
    )
    for axis, (column, label, log) in zip(axes.flat, quantities):
        for name, group in histories.groupby("case", sort=False):
            values = group[column].where(group[column] > 0) if log else group[column]
            line, = axis.plot(group["iteration"], values, marker="o", markersize=4, label=name)
            if column == "subspace_error":
                axis.axhline(group["error_floor"].iloc[0], color=line.get_color(), ls=":", lw=1)
        axis.set(xlabel="SCF update", ylabel=label, yscale="log" if log else "linear")
        axis.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("River SCF convergence · dotted lines mark numerical error floors")
    fig.savefig(out / "river_scf_convergence.png", dpi=190)
    plt.close(fig)


def run_diagnostics(X_train, X_test, y_train, y_test, settings, high_dim_train, results):
    """Save all convergence evidence, held-out embeddings and projector contributions."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    convergence = results / "convergence_analysis"
    reproduction = results / "paper_reproduction"
    river = results / "river_classification"
    noise = results / "noise_sensitivity"
    for directory in (convergence, reproduction, river, noise):
        directory.mkdir(parents=True, exist_ok=True)

    histories, references = [], []
    plain_basis = None
    for name, X in [("28 features", X_train), ("448 features, seed 0", high_dim_train)]:
        A, B = scatter_matrices(X, y_train, alpha=settings["alpha"])
        result, history, reference = analyze_scf(A, B, settings["k"], settings["scf"])
        if X is X_train:
            plain_basis = result.basis
        histories.append(history.assign(case=name))
        references.append({"case": name, **reference, "eligible_transitions": int(history["quadratic_ratio"].count())})
    history = pd.concat(histories, ignore_index=True)
    history.to_csv(convergence / "river_scf_history.csv", index=False)
    references = pd.DataFrame(references)
    references.to_csv(convergence / "river_scf_reference.csv", index=False)
    plot_convergence(plt, history, convergence)
    if references["eligible_transitions"].min() < MIN_LOCAL_TRANSITIONS:
        example = reproduce_example2(reproduction)
        fig, axis = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
        axis.plot(example["alpha"], example["observed_coefficient"], "o-", label="Observed quadratic ratio")
        axis.plot(example["alpha"], example["coupling_estimate"], "s--", label="Off-diagonal estimate ÷ gap")
        axis.set(xlabel="Laplacian shift α", ylabel="Quadratic coefficient", xticks=PAPER_GRID,
                 title="Paper Example 2 · 400 dimensions, 10 retained")
        axis.grid(alpha=0.25)
        axis.legend()
        fig.savefig(reproduction / "example2_quadratic_coefficients.png", dpi=190)
        plt.close(fig)

    plot_embeddings(plt, X_train, X_test, y_train, y_test, settings, river)
    pca_basis = PCAProjection(settings["k"]).fit(X_train).pca_.components_.T
    features = pd.DataFrame({
        "feature": settings["features"],
        "PCA_projector_diagonal": np.square(pca_basis).sum(axis=1),
        "SCF_projector_diagonal": np.square(plain_basis).sum(axis=1),
    })
    np.testing.assert_allclose(features.iloc[:, 1:].sum(), settings["k"], atol=1e-12)
    features.sort_values("SCF_projector_diagonal", ascending=False).to_csv(river / "feature_projectors.csv", index=False)
    plot_noise(plt, pd.read_csv(noise / "noise_summary.csv"), noise)
