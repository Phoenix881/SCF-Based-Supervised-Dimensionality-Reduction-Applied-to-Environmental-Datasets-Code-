"""Supervised scatter matrices and dense SCF for the real trace ratio problem."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy import linalg


@dataclass(frozen=True)
class SCFIteration:
    """Diagnostics at one basis, starting with the initial basis at iteration zero."""

    iteration: int
    basis: np.ndarray
    objective: float
    residual: float
    absolute_residual: float
    spectral_gap: float
    gap_resolved: bool
    top_eigenvalue_sum: float
    relative_certificate: float
    ratio_error_bound: float
    subspace_step: float
    orthogonality_error: float


@dataclass(frozen=True)
class SCFResult:
    """Final solution and the basis history for subspace error calculations."""

    history: tuple[SCFIteration, ...]
    stop_reason: str

    @property
    def basis(self):
        return self.history[-1].basis

    @property
    def objective(self):
        return self.history[-1].objective

    @property
    def converged(self):
        return self.stop_reason == "tolerance"


def _real_array(value, name):
    array = np.asarray(value)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must be real")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _positive_scalar(value, name):
    value = _real_array(value, name)
    if value.ndim != 0 or value <= 0:
        raise ValueError(f"{name} must be a positive scalar")
    return float(value)


def _symmetric_matrix(value, name):
    matrix = _real_array(value, name)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.size == 0:
        raise ValueError(f"{name} must be a nonempty square matrix")
    scale = np.max(np.abs(matrix))
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12 * scale):
        raise ValueError(f"{name} must be symmetric")
    return 0.5 * matrix + 0.5 * matrix.T


def _check_positive_definite(matrix):
    try:
        linalg.cholesky(matrix)
    except linalg.LinAlgError as error:
        raise ValueError("B must be positive definite in float64") from error


def scatter_matrices(X, y, *, alpha):
    """Build A = S_between / N and B = S_within / N + alpha I from labeled rows.

    Use preprocessed training rows for X and one finite numeric or text label
    per row for y. Both scatters use the same normalization by N.
    """
    X = _real_array(X, "X")
    alpha = _positive_scalar(alpha, "alpha")
    if X.ndim != 2 or X.size == 0:
        raise ValueError("X must be a nonempty sample-by-feature matrix")
    sample_count, feature_count = X.shape
    labels = np.asarray(y)
    if labels.shape != (sample_count,):
        raise ValueError("y must contain one label per row of X")
    numeric = labels.dtype.kind in "biuf" and np.isfinite(labels).all()
    text = labels.dtype.kind in "US" or (
        labels.dtype.kind == "O" and all(isinstance(label, str) for label in labels)
    )
    if not (numeric or text):
        raise ValueError("y must contain finite numeric labels or text labels")
    classes, class_indices = np.unique(labels, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("At least two classes are required")

    overall_mean = X.mean(axis=0)
    within = np.zeros((feature_count, feature_count))
    between = np.zeros_like(within)
    for index in range(len(classes)):
        samples = X[class_indices == index]
        class_mean = samples.mean(axis=0)
        centered = samples - class_mean
        mean_difference = class_mean - overall_mean
        within += centered.T.dot(centered)
        between += len(samples) * np.outer(mean_difference, mean_difference)

    A = _symmetric_matrix(between / sample_count, "A")
    B = _symmetric_matrix(within / sample_count + alpha * np.eye(feature_count), "B")
    _check_positive_definite(B)
    return A, B


def trace_ratio(A, B, basis):
    """Evaluate the ratio of traces for compatible matrices and a column basis."""
    numerator = np.trace(basis.T.dot(np.dot(A, basis)))
    denominator = np.trace(basis.T.dot(np.dot(B, basis)))
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("The trace ratio denominator must be finite and positive")
    ratio = numerator / denominator
    if not np.isfinite(ratio):
        raise ValueError("The trace ratio must be finite")
    return float(ratio)


def subspace_distance(basis, other):
    """Return the largest sine of the principal angles between orthonormal bases.

    The bases must have the same shape. The distance equals the spectral norm
    of the difference of their orthogonal projectors.
    """
    return float(linalg.norm(other - basis.dot(basis.T.dot(other)), ord=2))


def _frobenius(matrix):
    return linalg.norm(matrix.ravel())


def solve_trace_ratio(A, B, k, *, initial_basis=None, tol=1e-10, max_iter=100, residual_only=False):
    """Maximize tr(V.T A V) / tr(V.T B V) over Euclidean-orthonormal V.

    Each update solves the symmetric eigensystem of A - psi(V) B and keeps
    the k largest algebraic eigenvectors. The default start is the first k
    coordinate vectors. max_iter counts updates, with iteration zero logged.

    The residual follows Cai et al. (2018), Eq. (4.1), in Frobenius norm.
    At iteration zero use the current Ritz matrix in the denominator. Require
    the residual, relative top-k eigenvalue sum, and relative ratio error
    bound to meet tol. Allow the residual's absolute norm to reach the
    roundoff scale of the two terms forming H, since cancellation in H can
    magnify its normalized residual.

    residual_only uses the paper's Eq. (4.1) stopping rule after an update,
    for reproducing its numerical example.
    """
    A = _symmetric_matrix(A, "A")
    B = _symmetric_matrix(B, "B")
    if A.shape != B.shape:
        raise ValueError("A and B must have matching shapes")
    dimension = A.shape[0]
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k < dimension:
        raise ValueError("k must be an integer with 1 <= k < matrix dimension")
    if isinstance(max_iter, bool) or not isinstance(max_iter, Integral) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    tol = _positive_scalar(tol, "tol")
    _check_positive_definite(B)
    min_denominator = linalg.eigvalsh(B)[:k].sum()
    if min_denominator <= 0:
        raise ValueError("Could not resolve a positive trace denominator bound for B in float64")

    identity = np.eye(k)
    if initial_basis is None:
        basis = np.eye(dimension, k)
    else:
        basis = _real_array(initial_basis, "initial_basis")
        if basis.shape != (dimension, k) or not np.allclose(
            basis.T.dot(basis), identity, atol=1e-10, rtol=0.0
        ):
            raise ValueError("initial_basis must have shape (n, k) and orthonormal columns")
        basis, _ = linalg.qr(basis, mode="economic")

    norm_A, norm_B = _frobenius(A), _frobenius(B)
    eps = np.finfo(np.float64).eps
    subspace_step = 0.0
    previous_eigenvalues = None
    history = []
    for iteration in range(max_iter + 1):
        objective = trace_ratio(A, B, basis)
        H = A - objective * B
        # Include the largest excluded eigenvalue to measure the gap at H(V).
        eigenvalues, eigenvectors = linalg.eigh(H, subset_by_index=(dimension - k - 1, dimension - 1))
        selected = eigenvalues[1:]
        spectral_gap = float(selected[0] - eigenvalues[0])
        top_sum = float(selected.sum())

        action = H.dot(basis)
        ritz = basis.T.dot(action)
        absolute_residual = _frobenius(action - basis.dot(ritz))
        linear_norm = _frobenius(ritz if previous_eigenvalues is None else previous_eigenvalues)
        residual_scale = _frobenius(H) + linear_norm
        residual = absolute_residual / residual_scale if residual_scale else 0.0
        term_scale = max(norm_A, abs(objective) * norm_B)
        relative_certificate = abs(top_sum / term_scale) / np.sqrt(k) if term_scale else 0.0
        # Evaluate the trace of H at the optimizer to bound ratio error.
        ratio_error_bound = abs(top_sum) / min_denominator
        roundoff_scale = (eps * dimension) * term_scale
        history.append(SCFIteration(
            iteration=iteration,
            basis=basis,
            objective=objective,
            residual=residual,
            absolute_residual=absolute_residual,
            spectral_gap=spectral_gap,
            gap_resolved=spectral_gap > roundoff_scale,
            top_eigenvalue_sum=top_sum,
            relative_certificate=relative_certificate,
            ratio_error_bound=ratio_error_bound,
            subspace_step=subspace_step,
            orthogonality_error=_frobenius(basis.T.dot(basis) - identity),
        ))
        residual_ok = residual <= tol or absolute_residual <= roundoff_scale
        certificate_ok = relative_certificate <= tol and ratio_error_bound <= tol * max(1.0, abs(objective))
        if residual_only:
            stopped = iteration > 0 and residual <= tol
        else:
            stopped = residual_ok and certificate_ok
        if stopped:
            return SCFResult(tuple(history), "tolerance")
        if iteration == max_iter:
            break

        next_basis = eigenvectors[:, 1:].copy()
        subspace_step = subspace_distance(basis, next_basis)
        basis = next_basis
        previous_eigenvalues = selected

    return SCFResult(tuple(history), "max_iter")
