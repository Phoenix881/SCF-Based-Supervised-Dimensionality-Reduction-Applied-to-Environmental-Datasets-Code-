"""Checks for noise pairing and independent SCF evidence."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from src.experiment_diagnostics import example2_matrices, verify_reference
from src.experiments import append_prefix, gaussian_features
from src.scf import solve_trace_ratio


def test_noise_is_seeded_shared_and_train_scaled():
    train, test = gaussian_features(123, 40, 40, 9)
    train_seed, test_seed = np.random.SeedSequence(123).spawn(2)
    raw_train = np.random.default_rng(train_seed).standard_normal((40, 9))
    raw_test = np.random.default_rng(test_seed).standard_normal((40, 9))
    assert_allclose(train.mean(axis=0), 0, atol=1e-14)
    assert_allclose(train.std(axis=0), 1, atol=1e-14)
    assert_allclose(test, (raw_test - raw_train.mean(axis=0)) / raw_train.std(axis=0))
    repeat_train, repeat_test = gaussian_features(123, 40, 40, 9)
    assert_array_equal(train, repeat_train)
    assert_array_equal(test, repeat_test)
    X = np.arange(80).reshape(40, 2)
    assert_array_equal(append_prefix(X, train, 2), X)
    assert_array_equal(append_prefix(X, train, 4), append_prefix(X, train, 11)[:, :4])


def test_paper_stopping_rule_is_opt_in():
    A = np.diag([0.0, 10.0, 2.0])
    B = np.diag([1.0, 100.0, 1.0])
    demo = solve_trace_ratio(A, B, 1, residual_only=True)
    primary = solve_trace_ratio(A, B, 1)
    assert demo.history[-1].iteration == 1
    assert demo.history[-1].residual <= 1e-10
    assert demo.history[-1].top_eigenvalue_sum > 1
    assert_allclose(demo.objective, 0.1)
    assert_allclose(primary.objective, 2.0)


def test_reference_certifies_the_top_k_sum_and_subspace():
    A, B = np.diag([6.0, 2.0, 1.0]), np.diag([2.0, 3.0, 1.0])
    # Coordinates 0 and 2 attain the optimum ratio of 7/3.
    basis, diagnostics = verify_reference(A, B, 2)
    assert_allclose(diagnostics["root"], 7 / 3, rtol=1e-14)
    assert_allclose(basis.dot(basis.T), np.diag([1.0, 0.0, 1.0]), atol=1e-14)
    assert abs(diagnostics["top_eigenvalue_sum"]) < 1e-13
    assert diagnostics["gap_resolved"]

    _, tied = verify_reference(2 * B, B, 2)
    assert not tied["gap_resolved"]


def test_example2_uses_a_positive_definite_unshifted_laplacian():
    A, B = example2_matrices(4, 0)
    assert_allclose(np.linalg.eigvalsh(A), np.arange(1, 17))
    assert np.linalg.eigvalsh(B)[0] > 0
    _, shifted = example2_matrices(4, 6)
    assert_array_equal(shifted - B, 6 * np.eye(16))
