"""Tests for the three-factor data generation and population moments."""

from __future__ import annotations

import numpy as np
import pytest

from subspace_mv.simulate import (
    IDIO_VAR_RANGE,
    LOADING_RANGES,
    make_sim_config,
    population_moments,
    sample_factor_loadings,
    sample_idiosyncratic_variances,
    simulate_returns,
)


def test_loadings_shape_and_ranges(calibration):
    rng = np.random.default_rng(0)
    B = sample_factor_loadings(500, rng)
    assert B.shape == (500, 3)
    for col, name in enumerate(("Mkt-RF", "SMB", "HML")):
        lo, hi = LOADING_RANGES[name]
        assert B[:, col].min() >= lo
        assert B[:, col].max() <= hi
        # Uniform draw: sample mean near midpoint of the range.
        assert abs(B[:, col].mean() - (lo + hi) / 2) < 0.05


def test_idiosyncratic_variance_range():
    rng = np.random.default_rng(1)
    v = sample_idiosyncratic_variances(2000, rng)
    lo, hi = IDIO_VAR_RANGE
    assert v.min() >= lo and v.max() <= hi
    assert abs(v.mean() - (lo + hi) / 2) < 0.01  # mean ~0.20 percent^2


def test_population_covariance_decomposition(calibration):
    rng = np.random.default_rng(2)
    cfg = make_sim_config(30, calibration, rng)
    mu, Sigma = population_moments(cfg)
    # Sigma = B Sigma_f B^T + diag(idio_var) exactly (alpha enters only the mean).
    expected = cfg.B @ calibration.cov @ cfg.B.T + np.diag(cfg.idio_var)
    np.testing.assert_allclose(Sigma, expected, rtol=1e-12, atol=1e-12)
    # mu = alpha + B mu_f exactly (Eq. 9).
    np.testing.assert_allclose(mu, cfg.alpha + cfg.B @ calibration.mean, rtol=1e-12)
    # Symmetric and positive definite.
    np.testing.assert_allclose(Sigma, Sigma.T, atol=1e-12)
    assert np.linalg.eigvalsh(Sigma).min() > 0


def test_simulated_sample_moments_converge(calibration):
    rng = np.random.default_rng(3)
    cfg = make_sim_config(10, calibration, rng)
    mu, Sigma = population_moments(cfg)
    returns = simulate_returns(cfg, 200_000, rng)  # large T -> law of large numbers
    assert returns.shape == (200_000, 10)
    np.testing.assert_allclose(returns.mean(axis=0), mu, atol=0.05)
    sample_cov = np.cov(returns, rowvar=False, ddof=1)
    np.testing.assert_allclose(sample_cov, Sigma, rtol=0.05, atol=0.1)


def test_implied_annualized_volatility_near_20pct(calibration):
    """The documented units check: mean annualized total vol ~ 20 percent."""
    rng = np.random.default_rng(4)
    cfg = make_sim_config(200, calibration, rng)
    _, Sigma = population_moments(cfg)
    monthly_vol = np.sqrt(np.diag(Sigma))
    annualized = monthly_vol * np.sqrt(12)
    assert 15.0 < annualized.mean() < 25.0
