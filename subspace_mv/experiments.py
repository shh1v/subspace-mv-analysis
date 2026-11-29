"""Monte Carlo experiments reproducing Chen & Yuan (2016) Figures 2-5.

Each experiment returns tidy numpy/pandas results; plotting lives in plots.py so
the numerical layer is testable without a display backend.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from subspace_mv.factor_data import FactorCalibration
from subspace_mv.portfolios import (
    GAMMA,
    adaptive_subspace_mv,
    estimate_num_factors,
    naive,
    population_markowitz,
    sample_markowitz,
    sample_moments,
    sharpe_ratio,
    subspace_mv,
    _eigh_descending,
)
from subspace_mv.simulate import make_sim_config, population_moments, simulate_returns


# --------------------------------------------------------------------------- #
# Figure 2: dimensionality vs relative efficiency
# --------------------------------------------------------------------------- #
@dataclass
class Figure2Result:
    N: int
    T: int
    d_values: np.ndarray  # (D,)
    rel_eff: np.ndarray  # (D,) mean over reps of s(w_d)/s(w*)
    naive_rel_eff: float  # mean over reps of s(naive)/s(w*)
    n_reps: int


# Figure 2 plotted d-range per market size (Chen & Yuan 2016, Fig. 2 axes):
# N=25 panels run d = 1..25; N=100 panels run d = 1..50. The paper never plots
# into the region d >= T where the sample covariance is singular (rank T-1) and
# the subspace rule 1/lambda_k divides by ~0 eigenvalues. Capping here removes
# the spurious cliff at d=T and matches the published ranges.
FIG2_DMAX = {25: 25, 100: 50}


def run_figure2_cell(
    N: int,
    T: int,
    calib: FactorCalibration,
    n_reps: int,
    seed: int,
    gamma: float = GAMMA,
    d_max: int | None = None,
) -> Figure2Result:
    """One (N, T) panel of Figure 2: relative efficiency s(w_d)/s(w*) vs d.

    d ranges 1..d_max, where d_max defaults to the paper's plotted limit
    (FIG2_DMAX: 25 for N=25, 50 for N=100) and is always kept < T so the
    subspace rule never divides by a near-zero (singular) eigenvalue. A fresh
    market (B, idio) is drawn per repetition, matching averaging over 1000
    simulated data sets.
    """
    if d_max is None:
        d_max = FIG2_DMAX.get(N, N)
    # Never enter the singular region: sample cov from T months has rank <= T-1.
    d_max = min(d_max, N, T - 1)
    d_values = np.arange(1, d_max + 1)
    rel_eff_sum = np.zeros(d_max)
    naive_sum = 0.0
    root = np.random.default_rng(seed)
    # Independent child streams so each rep is reproducible and decorrelated.
    seeds = root.integers(0, 2**63 - 1, size=n_reps)

    for rep in range(n_reps):
        rng = np.random.default_rng(seeds[rep])
        cfg = make_sim_config(N, calib, rng)
        mu, Sigma = population_moments(cfg)
        w_star = population_markowitz(mu, Sigma, gamma=gamma)
        s_star = sharpe_ratio(w_star, mu, Sigma)

        returns = simulate_returns(cfg, T, rng)
        mu_hat, sigma_hat = sample_moments(returns)
        eig = _eigh_descending(sigma_hat)  # reuse across all d

        for i, d in enumerate(d_values):
            w_d = subspace_mv(mu_hat, sigma_hat, int(d), gamma=gamma, eig=eig)
            rel_eff_sum[i] += sharpe_ratio(w_d, mu, Sigma) / s_star

        w_naive = naive(N)
        naive_sum += sharpe_ratio(w_naive, mu, Sigma) / s_star

    return Figure2Result(
        N=N,
        T=T,
        d_values=d_values,
        rel_eff=rel_eff_sum / n_reps,
        naive_rel_eff=naive_sum / n_reps,
        n_reps=n_reps,
    )


def figure2_to_dataframe(results: list[Figure2Result]) -> pd.DataFrame:
    """Flatten Figure 2 cells into a tidy long-format DataFrame."""
    rows = []
    for r in results:
        for d, re in zip(r.d_values, r.rel_eff):
            rows.append(
                {"N": r.N, "T": r.T, "d": int(d), "rel_eff": re,
                 "naive_rel_eff": r.naive_rel_eff, "n_reps": r.n_reps}
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Adaptive d selection frequency (the paper's 953/1000 claim)
# --------------------------------------------------------------------------- #
def run_dhat_frequency(
    N: int, T: int, calib: FactorCalibration, n_reps: int, seed: int, k_max: int = 8
) -> dict[int, int]:
    """Frequency of selected d_hat (corrected Bai-Ng) over n_reps simulations."""
    root = np.random.default_rng(seed)
    seeds = root.integers(0, 2**63 - 1, size=n_reps)
    counts: dict[int, int] = {}
    for rep in range(n_reps):
        rng = np.random.default_rng(seeds[rep])
        cfg = make_sim_config(N, calib, rng)
        returns = simulate_returns(cfg, T, rng)
        _, sigma_hat = sample_moments(returns)
        d_hat, _ = estimate_num_factors(sigma_hat, T, k_max=k_max)
        counts[d_hat] = counts.get(d_hat, 0) + 1
    return dict(sorted(counts.items()))


# --------------------------------------------------------------------------- #
# Figure 3: Sharpe comparison vs market size for several T
# --------------------------------------------------------------------------- #
@dataclass
class Figure3Result:
    T: int
    N_values: np.ndarray
    oracle: np.ndarray
    adaptive: np.ndarray
    sample: np.ndarray
    naive: np.ndarray
    n_reps: int


def run_figure3_cell(
    T: int,
    N_values: list[int],
    calib: FactorCalibration,
    n_reps: int,
    seed: int,
    gamma: float = GAMMA,
    k_max: int = 8,
    report_decimals: int | None = 2,
) -> Figure3Result:
    """One T panel of Figure 3: mean population Sharpe of each rule vs market size N.

    report_decimals sets the REPORTING precision of the averaged Sharpe ratios:
    the Monte Carlo averaging is done at full float precision, then the reported
    means are rounded to this many decimal places (default 2). Pass None for the
    true full-precision smooth curve. Pass 1 to reproduce the coarser
    plateau-then-step look of Chen & Yuan's Figure 3 (a smooth concave oracle
    curve read at low y-axis resolution). See REPLICATION.md Section 4.3.
    """
    N_arr = np.asarray(N_values)
    oracle = np.zeros(len(N_arr))
    adaptive = np.zeros(len(N_arr))
    sample = np.zeros(len(N_arr))
    naive_s = np.zeros(len(N_arr))
    root = np.random.default_rng(seed)

    for j, N in enumerate(N_arr):
        seeds = root.integers(0, 2**63 - 1, size=n_reps)
        for rep in range(n_reps):
            rng = np.random.default_rng(seeds[rep])
            cfg = make_sim_config(int(N), calib, rng)
            mu, Sigma = population_moments(cfg)
            w_star = population_markowitz(mu, Sigma, gamma=gamma)
            oracle[j] += sharpe_ratio(w_star, mu, Sigma)

            returns = simulate_returns(cfg, T, rng)
            mu_hat, sigma_hat = sample_moments(returns)
            w_adapt, _ = adaptive_subspace_mv(mu_hat, sigma_hat, T, gamma=gamma, k_max=k_max)
            adaptive[j] += sharpe_ratio(w_adapt, mu, Sigma)
            w_samp = sample_markowitz(mu_hat, sigma_hat, gamma=gamma)
            sample[j] += sharpe_ratio(w_samp, mu, Sigma)
            naive_s[j] += sharpe_ratio(naive(int(N)), mu, Sigma)

    # Full-precision Monte Carlo means; round only at the reporting boundary.
    oracle_mean = oracle / n_reps
    adaptive_mean = adaptive / n_reps
    sample_mean = sample / n_reps
    naive_mean = naive_s / n_reps
    if report_decimals is not None:
        oracle_mean = np.round(oracle_mean, report_decimals)
        adaptive_mean = np.round(adaptive_mean, report_decimals)
        sample_mean = np.round(sample_mean, report_decimals)
        naive_mean = np.round(naive_mean, report_decimals)

    return Figure3Result(
        T=T,
        N_values=N_arr,
        oracle=oracle_mean,
        adaptive=adaptive_mean,
        sample=sample_mean,
        naive=naive_mean,
        n_reps=n_reps,
    )


def figure3_to_dataframe(results: list[Figure3Result]) -> pd.DataFrame:
    """Flatten Figure 3 cells into a tidy long-format DataFrame."""
    rows = []
    for r in results:
        for i, N in enumerate(r.N_values):
            rows.append(
                {
                    "T": r.T,
                    "N": int(N),
                    "oracle": r.oracle[i],
                    "adaptive_subspace": r.adaptive[i],
                    "sample": r.sample[i],
                    "naive": r.naive[i],
                    "n_reps": r.n_reps,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figure 4: holdings (single representative draw), N=100, T=120
# --------------------------------------------------------------------------- #
@dataclass
class Figure4Result:
    asset_index: np.ndarray
    sample_holdings: np.ndarray
    subspace_holdings: np.ndarray
    oracle_holdings: np.ndarray
    d_hat: int


def run_figure4(
    calib: FactorCalibration,
    N: int = 100,
    T: int = 120,
    seed: int = 0,
    gamma: float = GAMMA,
    k_max: int = 8,
) -> Figure4Result:
    """A single representative draw's holdings: sample vs subspace vs oracle."""
    rng = np.random.default_rng(seed)
    cfg = make_sim_config(N, calib, rng)
    mu, Sigma = population_moments(cfg)
    w_oracle = population_markowitz(mu, Sigma, gamma=gamma)

    returns = simulate_returns(cfg, T, rng)
    mu_hat, sigma_hat = sample_moments(returns)
    w_sample = sample_markowitz(mu_hat, sigma_hat, gamma=gamma)
    w_subspace, d_hat = adaptive_subspace_mv(mu_hat, sigma_hat, T, gamma=gamma, k_max=k_max)

    return Figure4Result(
        asset_index=np.arange(1, N + 1),
        sample_holdings=w_sample,
        subspace_holdings=w_subspace,
        oracle_holdings=w_oracle,
        d_hat=d_hat,
    )


# --------------------------------------------------------------------------- #
# Figure 5: turnover over a 50-year rolling evaluation
# --------------------------------------------------------------------------- #
@dataclass
class Figure5Result:
    T: int
    subspace_turnover: np.ndarray
    sample_turnover: np.ndarray


def _turnover(weights: np.ndarray) -> np.ndarray:
    """L1 turnover sum_j |w_{t+1,j} - w_{t,j}| between consecutive monthly weights."""
    return np.abs(np.diff(weights, axis=0)).sum(axis=1)


def run_figure5(
    calib: FactorCalibration,
    T: int,
    N: int = 100,
    n_eval_months: int = 600,  # 50 years
    seed: int = 0,
    gamma: float = GAMMA,
    k_max: int = 8,
) -> Figure5Result:
    """Rolling-window turnover for subspace vs sample MV over a 50-year period.

    One fixed market (B, idio) is drawn; a return path of length T + n_eval
    months is simulated. At each month t we estimate on the trailing T months
    and record holdings, then compute monthly turnover across the eval period.
    """
    rng = np.random.default_rng(seed)
    cfg = make_sim_config(N, calib, rng)
    total_months = T + n_eval_months
    returns = simulate_returns(cfg, total_months, rng)

    sub_weights = np.empty((n_eval_months, N))
    samp_weights = np.empty((n_eval_months, N))
    for i in range(n_eval_months):
        window = returns[i : i + T]  # trailing T-month estimation window
        mu_hat, sigma_hat = sample_moments(window)
        w_sub, _ = adaptive_subspace_mv(mu_hat, sigma_hat, T, gamma=gamma, k_max=k_max)
        w_samp = sample_markowitz(mu_hat, sigma_hat, gamma=gamma)
        sub_weights[i] = w_sub
        samp_weights[i] = w_samp

    return Figure5Result(
        T=T,
        subspace_turnover=_turnover(sub_weights),
        sample_turnover=_turnover(samp_weights),
    )
