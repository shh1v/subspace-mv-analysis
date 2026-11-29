"""Tests for portfolio formulas, Sharpe, eigen-ordering, and the Bai-Ng criterion."""

from __future__ import annotations

import numpy as np
import pytest

from subspace_mv.portfolios import (
    _eigh_descending,
    bai_ng_criterion,
    estimate_num_factors,
    naive,
    population_markowitz,
    sample_markowitz,
    sample_moments,
    sharpe_ratio,
    subspace_mv,
)


def test_population_markowitz_small_analytic():
    # Diagonal Sigma makes w* = mu / (gamma * diag(Sigma)) analytically.
    Sigma = np.diag([2.0, 4.0])
    mu = np.array([1.0, 2.0])
    w = population_markowitz(mu, Sigma, gamma=1.0)
    np.testing.assert_allclose(w, [0.5, 0.5])
    # gamma scales weights inversely.
    w2 = population_markowitz(mu, Sigma, gamma=2.0)
    np.testing.assert_allclose(w2, w / 2)


def test_sample_markowitz_uses_pseudoinverse_when_singular():
    # N > T forces a rank-deficient sample covariance; pinv must not raise.
    rng = np.random.default_rng(0)
    returns = rng.normal(size=(5, 10))  # T=5, N=10
    mu_hat, sigma_hat = sample_moments(returns)
    w = sample_markowitz(mu_hat, sigma_hat)
    assert w.shape == (10,)
    assert np.all(np.isfinite(w))
    # pinv @ mu matches lstsq solution on the singular system.
    np.testing.assert_allclose(w, np.linalg.lstsq(sigma_hat, mu_hat, rcond=None)[0], atol=1e-8)


def test_naive_weights():
    w = naive(4)
    np.testing.assert_allclose(w, 0.25)
    assert abs(w.sum() - 1.0) < 1e-12


def test_eigh_descending_order():
    A = np.array([[2.0, 0.0], [0.0, 5.0]])
    vals, vecs = _eigh_descending(A)
    assert vals[0] >= vals[1]
    np.testing.assert_allclose(vals, [5.0, 2.0])
    # Eigenvectors orthonormal.
    np.testing.assert_allclose(vecs.T @ vecs, np.eye(2), atol=1e-12)


def test_subspace_full_rank_equals_sample_markowitz():
    # With d = N, the subspace spans R^N, so w_d equals the (pinv) sample MV.
    rng = np.random.default_rng(1)
    returns = rng.normal(size=(50, 6))
    mu_hat, sigma_hat = sample_moments(returns)
    w_full = subspace_mv(mu_hat, sigma_hat, d=6)
    w_sample = sample_markowitz(mu_hat, sigma_hat)
    np.testing.assert_allclose(w_full, w_sample, atol=1e-8)


def test_subspace_d1_is_leading_eigenportfolio():
    rng = np.random.default_rng(2)
    returns = rng.normal(size=(100, 5))
    mu_hat, sigma_hat = sample_moments(returns)
    vals, vecs = _eigh_descending(sigma_hat)
    w1 = subspace_mv(mu_hat, sigma_hat, d=1)
    expected = (vecs[:, 0] @ mu_hat / vals[0]) * vecs[:, 0]
    np.testing.assert_allclose(w1, expected, atol=1e-10)


def test_sharpe_matches_definition():
    mu = np.array([1.0, 1.0])
    Sigma = np.diag([1.0, 1.0])
    w = np.array([3.0, 4.0])
    # s = w.mu / sqrt(w.Sigma.w) = 7 / 5.
    assert abs(sharpe_ratio(w, mu, Sigma) - 7.0 / 5.0) < 1e-12


def test_sharpe_scale_invariant():
    mu = np.array([0.5, 0.3])
    Sigma = np.array([[1.0, 0.2], [0.2, 2.0]])
    w = np.array([1.0, -0.5])
    assert abs(sharpe_ratio(w, mu, Sigma) - sharpe_ratio(10 * w, mu, Sigma)) < 1e-12


def test_oracle_sharpe_is_maximal():
    # s(w*) = sqrt(mu^T Sigma^-1 mu) upper-bounds any other portfolio (Eq. 3).
    rng = np.random.default_rng(3)
    Sigma = rng.normal(size=(6, 6))
    Sigma = Sigma @ Sigma.T + np.eye(6)
    mu = rng.normal(size=6)
    w_star = population_markowitz(mu, Sigma)
    s_star = sharpe_ratio(w_star, mu, Sigma)
    for _ in range(200):
        w = rng.normal(size=6)
        assert sharpe_ratio(w, mu, Sigma) <= s_star + 1e-9
    np.testing.assert_allclose(s_star, np.sqrt(mu @ np.linalg.solve(Sigma, mu)))


def test_bai_ng_penalty_and_residual_formula():
    # Build a matrix with known descending eigenvalues; verify IC formula exactly.
    eigs = np.array([10.0, 5.0, 3.0, 0.5, 0.4, 0.3])
    A = np.diag(eigs)
    N, T, k_max = 6, 50, 4
    ic = bai_ng_criterion(A, n_obs=T, k_max=k_max)
    penalty_unit = (N + T) / (N * T) * np.log(N * T / (N + T))
    for i, k in enumerate(range(1, k_max + 1)):
        residual = eigs[k:].sum()  # discarded eigenvalues, not squared
        expected = np.log(residual) + k * penalty_unit
        assert abs(ic[i] - expected) < 1e-12


def test_bai_ng_recovers_three_factors_synthetic():
    # Synthetic 3-factor covariance: 3 large spiked eigenvalues + small noise floor.
    rng = np.random.default_rng(4)
    N = 40
    B = rng.normal(size=(N, 3)) * np.array([3.0, 2.0, 1.5])
    Sigma = B @ B.T + 0.05 * np.eye(N)  # clear 3-factor spike structure
    d_hat, ic = estimate_num_factors(Sigma, n_obs=120, k_max=8)
    assert d_hat == 3
