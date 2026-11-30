"""Unit tests for the seven Section 3.2 portfolio rules and covariance conventions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import beta as beta_fn, betainc

from subspace_mv.empirical_portfolios import (
    cov_ddof1,
    cov_ml,
    cov_tilde,
    jorion_pj,
    kan_zhou,
    naive_weights,
    sample_mv,
    squared_sharpe_adjusted,
    tu_zhou_kzn,
    tu_zhou_sn,
    unregularized_incomplete_beta,
)
from subspace_mv.portfolios import sample_moments


@pytest.fixture
def small_panel():
    """A well-conditioned (T=120, N=8) return panel with T > N + 2."""
    rng = np.random.default_rng(42)
    N, T = 8, 120
    mu = rng.uniform(0.004, 0.012, N)
    A = rng.normal(size=(N, N))
    cov = A @ A.T / N * 0.001 + np.eye(N) * 0.002
    R = rng.multivariate_normal(mu, cov, size=T)
    mu_hat, _ = sample_moments(R)
    return R, mu_hat, N, T


# --------------------------------------------------------------------------- #
# Covariance conventions
# --------------------------------------------------------------------------- #
def test_cov_conventions_relationships(small_panel):
    R, _, N, T = small_panel
    S1 = cov_ddof1(R)
    S_T = cov_ml(R)
    # S_T = (T-1)/T * S_{T-1}
    np.testing.assert_allclose(S_T, (T - 1) / T * S1, rtol=1e-12)
    St = cov_tilde(S1, T, N)
    # S_tilde = (T-1)/(T-N-2) S_{T-1} = T/(T-N-2) S_T
    np.testing.assert_allclose(St, (T - 1) / (T - N - 2) * S1, rtol=1e-12)
    np.testing.assert_allclose(St, T / (T - N - 2) * S_T, rtol=1e-12)


def test_cov_tilde_requires_T_gt_N_plus_2():
    S1 = np.eye(5)
    with pytest.raises(ValueError):
        cov_tilde(S1, T=6, N=5)  # T - N - 2 = -1 <= 0


# --------------------------------------------------------------------------- #
# Incomplete beta and adjusted squared Sharpe
# --------------------------------------------------------------------------- #
def test_unregularized_incomplete_beta_matches_scipy():
    a, b, x = 3.0, 5.0, 0.4
    expected = betainc(a, b, x) * beta_fn(a, b)
    assert unregularized_incomplete_beta(a, b, x) == pytest.approx(expected)
    # At x=1 the unregularized incomplete beta equals the complete beta B(a,b).
    assert unregularized_incomplete_beta(a, b, 1.0) == pytest.approx(beta_fn(a, b))


def test_adjusted_squared_sharpe_shrinks_toward_zero(small_panel):
    """theta_a^2 should be below the raw plug-in squared Sharpe (bias correction)."""
    R, mu_hat, N, T = small_panel
    S_T = cov_ml(R)
    theta_sq = mu_hat @ np.linalg.inv(S_T) @ mu_hat
    theta_a = squared_sharpe_adjusted(theta_sq, N, T)
    assert theta_a < theta_sq
    assert theta_a > 0  # positive for this well-conditioned draw


# --------------------------------------------------------------------------- #
# A. Sample MV / B. Naive
# --------------------------------------------------------------------------- #
def test_naive_weights_sum_to_one():
    w = naive_weights(10)
    assert w.shape == (10,)
    assert w.sum() == pytest.approx(1.0)
    assert np.all(w == 0.1)


def test_sample_mv_matches_closed_form(small_panel):
    R, mu_hat, N, T = small_panel
    S1 = cov_ddof1(R)
    w = sample_mv(mu_hat, S1, gamma=3.0)
    expected = np.linalg.pinv(S1) @ mu_hat / 3.0
    np.testing.assert_allclose(w, expected, rtol=1e-10)


def test_sample_mv_handles_singular_covariance():
    """N > T gives a singular sample covariance; pinv keeps Sample MV finite."""
    rng = np.random.default_rng(1)
    R = rng.normal(size=(40, 60))  # T=40 < N=60
    mu_hat, _ = sample_moments(R)
    S1 = cov_ddof1(R)
    w = sample_mv(mu_hat, S1, gamma=3.0)
    assert w.shape == (60,)
    assert np.all(np.isfinite(w))


# --------------------------------------------------------------------------- #
# D-G. Combination / shrinkage rules produce finite weights when T > N + 2
# --------------------------------------------------------------------------- #
def test_all_rules_finite_when_applicable(small_panel):
    R, mu_hat, N, T = small_panel
    S1 = cov_ddof1(R)
    g = 3.0
    for w in [
        jorion_pj(mu_hat, S1, T, N, g),
        kan_zhou(mu_hat, S1, T, N, g),
        tu_zhou_sn(mu_hat, S1, T, N, g)[0],
        tu_zhou_kzn(mu_hat, S1, T, N, g)[0],
    ]:
        assert w.shape == (N,)
        assert np.all(np.isfinite(w))


def test_combination_rules_return_delta_in_record(small_panel):
    """S&N and KZ&N expose their estimated combination coefficient."""
    R, mu_hat, N, T = small_panel
    S1 = cov_ddof1(R)
    _, delta_sn = tu_zhou_sn(mu_hat, S1, T, N, 3.0)
    _, delta_kzn = tu_zhou_kzn(mu_hat, S1, T, N, 3.0)
    assert np.isfinite(delta_sn)
    assert np.isfinite(delta_kzn)


def test_kan_zhou_three_fund_combines_tangency_and_gmv(small_panel):
    """KZ weight lies in span{S_T^{-1} mu_hat, S_T^{-1} 1} (a three-fund rule)."""
    R, mu_hat, N, T = small_panel
    S1 = cov_ddof1(R)
    S_T_inv = np.linalg.inv(cov_ml(R))
    ones = np.ones(N)
    basis = np.column_stack([S_T_inv @ mu_hat, S_T_inv @ ones])
    w = kan_zhou(mu_hat, S1, T, N, gamma=3.0)
    # Projection residual onto the 2-D span should be ~0.
    coef, *_ = np.linalg.lstsq(basis, w, rcond=None)
    resid = np.linalg.norm(w - basis @ coef)
    assert resid < 1e-10


def test_gamma_scales_weights_inversely(small_panel):
    """All mean-based rules scale as 1/gamma (Sharpe is gamma-invariant)."""
    R, mu_hat, N, T = small_panel
    S1 = cov_ddof1(R)
    w1 = sample_mv(mu_hat, S1, gamma=1.0)
    w3 = sample_mv(mu_hat, S1, gamma=3.0)
    np.testing.assert_allclose(w3, w1 / 3.0, rtol=1e-12)
    kz1 = kan_zhou(mu_hat, S1, T, N, gamma=1.0)
    kz3 = kan_zhou(mu_hat, S1, T, N, gamma=3.0)
    np.testing.assert_allclose(kz3, kz1 / 3.0, rtol=1e-12)
