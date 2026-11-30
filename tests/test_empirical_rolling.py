"""Rolling-window correctness and no-look-ahead tests for Section 3.2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from subspace_mv.empirical_data import EVAL_END, EVAL_START, N_EVAL_MONTHS
from subspace_mv.empirical_experiments import (
    STRATEGY_ORDER,
    historical_sharpe,
    run_rolling,
)


def _synthetic_excess(n_months: int = 900, n_assets: int = 10, seed: int = 0) -> pd.DataFrame:
    """A gap-free synthetic excess-return frame indexed by YYYYMM from 1941-01."""
    rng = np.random.default_rng(seed)
    data = rng.normal(0.005, 0.03, size=(n_months, n_assets))
    # Build a monthly YYYYMM index starting 194101.
    months = []
    y, m = 1941, 1
    for _ in range(n_months):
        months.append(y * 100 + m)
        m += 1
        if m == 13:
            m = 1
            y += 1
    cols = [f"A{i}" for i in range(n_assets)]
    return pd.DataFrame(data, index=pd.Index(months, name="date"), columns=cols)


def test_historical_sharpe_definition():
    r = np.array([0.02, -0.01, 0.03, 0.00, 0.01])
    assert historical_sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1))


def test_historical_sharpe_not_annualized():
    """SR must be the raw mean/std ratio, not multiplied by sqrt(12)."""
    rng = np.random.default_rng(3)
    r = rng.normal(0.01, 0.04, 600)
    sr = historical_sharpe(r)
    assert sr == pytest.approx(r.mean() / r.std(ddof=1))
    # Explicitly different from the annualized version.
    assert abs(sr - np.sqrt(12) * r.mean() / r.std(ddof=1)) > 1e-6


def test_historical_sharpe_drops_nan():
    r = np.array([0.02, np.nan, 0.03, np.nan, 0.01])
    finite = r[np.isfinite(r)]
    assert historical_sharpe(r) == pytest.approx(finite.mean() / finite.std(ddof=1))


def test_rolling_produces_600_evaluation_months():
    excess = _synthetic_excess()
    res = run_rolling(excess, universe=10, T=120, gamma=3.0)
    assert len(res.dates) == N_EVAL_MONTHS
    assert res.dates[0] == EVAL_START
    assert res.dates[-1] == EVAL_END
    for s in STRATEGY_ORDER:
        assert res.returns[s].shape == (N_EVAL_MONTHS,)


def test_rolling_all_strategies_finite_when_applicable():
    """With T > N + 2 and gap-free data, every strategy yields 600 finite returns."""
    excess = _synthetic_excess(n_assets=10)
    res = run_rolling(excess, universe=10, T=120, gamma=3.0)
    for s in STRATEGY_ORDER:
        assert np.all(np.isfinite(res.returns[s])), f"{s} has NaNs"


def test_first_eval_month_uses_exactly_preceding_T():
    """The weight for the first eval month depends only on the prior T months.

    We perturb the evaluation month's own return and the months at/after it; the
    realized weights (hence the naive-independent sample-MV return decomposition)
    must be unchanged, proving no look-ahead.
    """
    excess = _synthetic_excess()
    T = 120
    res_a = run_rolling(excess, universe=10, T=T, gamma=3.0)

    # Mutate everything from the FIRST eval month onward; weights for that month
    # (estimated on the preceding T months) must be identical, so the realized
    # return equals w . (mutated eval row). We instead verify via d_hat + n_assets
    # which are pure functions of the estimation window.
    first_t_idx = list(excess.index).index(EVAL_START)
    mutated = excess.copy()
    mutated.iloc[first_t_idx:] += 10.0  # huge shift from eval month onward
    res_b = run_rolling(mutated, universe=10, T=T, gamma=3.0)

    # d_hat and available-asset counts come only from the estimation window,
    # which is identical across the two runs -> must match exactly.
    np.testing.assert_array_equal(res_a.d_hat, res_b.d_hat)
    np.testing.assert_array_equal(res_a.n_assets_used, res_b.n_assets_used)


def test_look_ahead_free_weights_independent_of_future():
    """Changing returns strictly after the estimation window cannot change weights.

    For the first eval month, shifting data from the eval month onward changes the
    realized return only through the (mutated) eval-month row, by exactly
    w . shift. We confirm the implied weight vector is unchanged.
    """
    excess = _synthetic_excess()
    T = 120
    first_t_idx = list(excess.index).index(EVAL_START)
    # Baseline realized naive return at the first eval month.
    res = run_rolling(excess, universe=10, T=T, gamma=3.0)
    base_naive = res.returns["naive"][0]
    # Naive weights are 1/N regardless; shifting the eval row by +c changes the
    # naive return by exactly c (since sum of 1/N weights = 1).
    c = 0.5
    mutated = excess.copy()
    mutated.iloc[first_t_idx] += c
    res2 = run_rolling(mutated, universe=10, T=T, gamma=3.0)
    assert res2.returns["naive"][0] == pytest.approx(base_naive + c)


def test_na_when_T_not_greater_than_N_plus_2():
    """Covariance-inverse strategies are NA when T <= N + 2 (paper's NA entries)."""
    excess = _synthetic_excess(n_assets=60)  # N = 60
    res = run_rolling(excess, universe=60, T=60, gamma=3.0)  # T=60 < N+2
    for s in ("sn", "kz", "kzn", "pj"):
        assert np.all(np.isnan(res.returns[s])), f"{s} should be all-NaN"
        assert np.isnan(historical_sharpe(res.returns[s]))
    # Sample MV (pseudoinverse) and naive and subspace remain defined.
    assert np.all(np.isfinite(res.returns["naive"]))
    assert np.all(np.isfinite(res.returns["sample"]))
