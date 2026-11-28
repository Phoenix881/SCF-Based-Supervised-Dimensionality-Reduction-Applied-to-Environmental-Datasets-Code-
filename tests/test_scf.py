"""Numerical checks on small problems with independently verified optima."""

from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import linalg, optimize

from src.scf import scatter_matrices, solve_trace_ratio, subspace_distance, trace_ratio


@pytest.fixture
def dense_problem():
    rng = np.random.default_rng(12)
    factor_A = rng.normal(size=(7, 7))
    factor_B = rng.normal(size=(7, 7))
    A = factor_A.T @ factor_A
    B = factor_B.T @ factor_B + 0.5 * np.eye(7)
    basis, _ = np.linalg.qr(rng.normal(size=(7, 2)))
    return A, B, basis


def test_scatter_matrices_use_class_sizes_and_regularize_singular_within_scatter():
    X = [[0, 0, 7], [2, 0, 7], [4, 2, 7], [4, 2, 7], [4, 2, 7]]
    labels = np.array(["a", "a", "b", "b", "b"], dtype=object)
    A, B = scatter_matrices(X, labels, alpha=0.25)
    assert_allclose(A, [[2.16, 1.44, 0], [1.44, 0.96, 0], [0, 0, 0]], atol=1e-14)
    assert_allclose(B, np.diag([0.65, 0.25, 0.25]), atol=1e-14)
    assert_allclose(linalg.eigvalsh(B), [0.25, 0.25, 0.65], atol=1e-14)


def test_diagonal_optimum_matches_enumeration_and_is_not_generalized_eigenvector_selection():
    A = np.diag([100.0, 9.0, 0.8, -70.0])
    B = np.diag([10.0, 1.0, 0.1, 1.0])
    coordinates = np.eye(4)
    initial = coordinates[:, :2]
    candidates = [coordinates[:, pair] for pair in combinations(range(4), 2)]
    optimum = max(np.trace(v.T @ A @ v) / np.trace(v.T @ B @ v) for v in candidates)
    result = solve_trace_ratio(A, B, 2, initial_basis=initial)

    # The first two coordinate vectors are stationary and have the two
    # largest individual quotients, but the best trace ratio uses e0 and e2.
    assert result.history[0].residual == 0.0
    assert result.history[0].top_eigenvalue_sum > 0.0
    assert result.converged
    assert result.objective > trace_ratio(A, B, initial)
    assert result.objective == pytest.approx(optimum, abs=1e-13)
    assert subspace_distance(result.basis, coordinates[:, [0, 2]]) < 1e-12


def test_dense_optimum_matches_independent_scalar_root(dense_problem):
    A, B, initial = dense_problem
    result = solve_trace_ratio(A, B, 2, initial_basis=initial, tol=1e-12)

    def top_sum(ratio):
        return np.linalg.eigvalsh(A - ratio * B)[-2:].sum()

    root = optimize.brentq(top_sum, 0.0, 100.0, xtol=1e-14)
    final = result.history[-1]
    final_eigenvalues = np.linalg.eigvalsh(A - result.objective * B)
    assert result.converged
    assert result.objective == pytest.approx(root, abs=1e-11)
    assert abs(top_sum(result.objective)) < 1e-11
    assert final.top_eigenvalue_sum == pytest.approx(top_sum(result.objective), abs=1e-12)
    assert final.spectral_gap == pytest.approx(final_eigenvalues[-2] - final_eigenvalues[-3], abs=1e-12)
    assert final.gap_resolved


def test_single_dimension_matches_generalized_rayleigh_quotient(dense_problem):
    A, B, initial = dense_problem
    expected = linalg.eigvalsh(A, B)[-1]
    result = solve_trace_ratio(A, B, 1, initial_basis=initial[:, :1])
    assert result.converged
    assert result.objective == pytest.approx(expected, abs=1e-9)


def test_orthogonality_and_monotone_objective_throughout_scf(dense_problem):
    A, B, initial = dense_problem
    result = solve_trace_ratio(A, B, 2, initial_basis=initial)
    objectives = np.array([item.objective for item in result.history])
    assert result.converged
    assert len(result.history) >= 3
    assert (np.diff(objectives) >= -1e-13).all()
    assert objectives[-1] > objectives[0]
    for item in result.history:
        assert_allclose(item.basis.T @ item.basis, np.eye(2), atol=1e-13, rtol=0)
        assert item.orthogonality_error < 1e-13


def test_trace_ratio_and_iterates_are_invariant_to_initial_basis_rotation(dense_problem):
    A, B, initial = dense_problem
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
    rotated = initial @ rotation
    assert trace_ratio(A, B, initial) == pytest.approx(trace_ratio(A, B, rotated), abs=1e-14)
    assert subspace_distance(initial, rotated) < 1e-14
    left = solve_trace_ratio(A, B, 2, initial_basis=initial)
    right = solve_trace_ratio(A, B, 2, initial_basis=rotated)
    assert left.converged and right.converged
    assert len(left.history) == len(right.history)
    for first, second in zip(left.history, right.history):
        assert first.objective == pytest.approx(second.objective, abs=1e-12)
        assert subspace_distance(first.basis, second.basis) < 1e-12


def test_residual_uses_the_matrix_at_the_updated_basis(dense_problem):
    A, B, initial = dense_problem
    result = solve_trace_ratio(A, B, 2, initial_basis=initial)
    before, after = result.history[:2]
    basis = after.basis
    previous = A - before.objective * B
    updated = A - after.objective * B
    selected = np.linalg.eigvalsh(previous)[-2:]
    complement = np.eye(len(A)) - basis @ basis.T
    expected = np.linalg.norm(complement @ updated @ basis, "fro") / (
        np.linalg.norm(updated, "fro") + np.linalg.norm(selected)
    )
    assert np.linalg.norm(complement @ previous @ basis) < 1e-12
    assert expected > 1e-4
    assert after.residual == pytest.approx(expected, abs=1e-13)
    assert after.subspace_step == pytest.approx(np.linalg.norm(
        basis @ basis.T - before.basis @ before.basis.T, ord=2
    ), abs=1e-13)
    assert result.history[-1].residual <= 1e-10


def test_small_scaled_certificate_does_not_hide_a_large_ratio_error():
    A = np.diag([1.0, 1e-12, 0.0])
    B = np.diag([1.0, 1e-16, 1.0])
    result = solve_trace_ratio(A, B, 1)
    start = result.history[0]
    assert start.residual == 0.0
    assert start.relative_certificate < 1e-10
    assert start.ratio_error_bound > 9000.0
    assert result.converged
    assert result.objective == pytest.approx(10_000.0)


@pytest.mark.parametrize("scale", [0.0, 0.1])
def test_proportional_problem_converges_with_unresolved_gap(dense_problem, scale):
    _, B, initial = dense_problem
    result = solve_trace_ratio(scale * B, B, 2, initial_basis=initial)
    assert result.converged
    assert result.objective == pytest.approx(scale, abs=1e-15)
    assert not result.history[-1].gap_resolved
    assert abs(result.history[-1].top_eigenvalue_sum) < 1e-13


def test_iteration_limit_reports_nonconvergence(dense_problem):
    A, B, initial = dense_problem
    result = solve_trace_ratio(A, B, 2, initial_basis=initial, max_iter=1, tol=1e-12)
    assert not result.converged
    assert result.stop_reason == "max_iter"
    assert [item.iteration for item in result.history] == [0, 1]


@pytest.mark.parametrize("B", [np.diag([1, 0, 1]), np.diag([1, -1, 1])])
def test_solver_rejects_non_positive_definite_B(B):
    with pytest.raises(ValueError, match="positive definite"):
        solve_trace_ratio(np.eye(3), B, 2)


@pytest.mark.parametrize("A, B, match", [
    (np.ones((2, 3)), np.eye(3), "square"),
    (np.eye(2), np.eye(3), "matching shapes"),
    (np.array([[1.0, 0.1], [0, 1.0]]), np.eye(2), "A must be symmetric"),
    (np.eye(2), np.array([[1.0, 0], [0.1, 1.0]]), "B must be symmetric"),
    (np.diag([np.nan, 1]), np.eye(2), "finite"),
    (np.eye(2), np.diag([1j, 1]), "real"),
])
def test_solver_rejects_invalid_matrices(A, B, match):
    with pytest.raises(ValueError, match=match):
        solve_trace_ratio(A, B, 1)


@pytest.mark.parametrize("k, kwargs, match", [
    (0, {}, "k must be an integer"),
    (3, {}, "k must be an integer"),
    (1.5, {}, "k must be an integer"),
    (True, {}, "k must be an integer"),
    (2, {"initial_basis": np.eye(2)}, "orthonormal columns"),
    (2, {"initial_basis": np.ones((3, 2))}, "orthonormal columns"),
    (2, {"tol": 0}, "tol must be a positive scalar"),
    (2, {"max_iter": 0}, "max_iter must be a positive integer"),
])
def test_solver_rejects_invalid_settings(k, kwargs, match):
    with pytest.raises(ValueError, match=match):
        solve_trace_ratio(np.eye(3), np.eye(3), k, **kwargs)


@pytest.mark.parametrize("labels, alpha, match", [
    ([0, 1], 0, "alpha must be a positive scalar"),
    ([0], 1, "one label per row"),
    ([0, 0], 1, "At least two classes"),
    ([0, np.nan], 1, "finite numeric labels"),
])
def test_scatter_rejects_invalid_labels_or_regularization(labels, alpha, match):
    with pytest.raises(ValueError, match=match):
        scatter_matrices([[0, 1], [1, 0]], labels, alpha=alpha)
