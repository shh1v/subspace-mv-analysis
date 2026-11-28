"""Reproducibility: fixed seeds give identical simulated data and results."""

from __future__ import annotations

import numpy as np

from subspace_mv.experiments import run_figure2_cell
from subspace_mv.simulate import make_sim_config, population_moments, simulate_returns


def test_same_seed_same_returns(calibration):
    cfg_a = make_sim_config(20, calibration, np.random.default_rng(7))
    cfg_b = make_sim_config(20, calibration, np.random.default_rng(7))
    np.testing.assert_array_equal(cfg_a.B, cfg_b.B)
    np.testing.assert_array_equal(cfg_a.idio_var, cfg_b.idio_var)
    r_a = simulate_returns(cfg_a, 50, np.random.default_rng(8))
    r_b = simulate_returns(cfg_b, 50, np.random.default_rng(8))
    np.testing.assert_array_equal(r_a, r_b)


def test_different_seed_different_returns(calibration):
    cfg = make_sim_config(20, calibration, np.random.default_rng(7))
    r_a = simulate_returns(cfg, 50, np.random.default_rng(8))
    r_b = simulate_returns(cfg, 50, np.random.default_rng(9))
    assert not np.allclose(r_a, r_b)


def test_figure2_cell_reproducible(calibration):
    r1 = run_figure2_cell(25, 120, calibration, n_reps=10, seed=42)
    r2 = run_figure2_cell(25, 120, calibration, n_reps=10, seed=42)
    np.testing.assert_array_equal(r1.rel_eff, r2.rel_eff)
    assert r1.naive_rel_eff == r2.naive_rel_eff


def test_population_moments_deterministic(calibration):
    cfg = make_sim_config(15, calibration, np.random.default_rng(11))
    mu1, s1 = population_moments(cfg)
    mu2, s2 = population_moments(cfg)
    np.testing.assert_array_equal(mu1, mu2)
    np.testing.assert_array_equal(s1, s2)
