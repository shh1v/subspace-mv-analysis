"""Rolling-window correctness and no-look-ahead tests for Section 3.2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from subspace_mv.empirical_data import EVAL_END, EVAL_START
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


def _block_months():
    """The 1961-2010 block of the synthetic index (600 months)."""
    months = np.asarray(_synthetic_excess().index)
    return months[(months >= EVAL_START) & (months <= EVAL_END)]


def test_rolling_eval_window_shrinks_with_T():
    """Eval period is the 1961-2010 block minus the leading T months (Section 3.2).

    The estimation window is drawn from within the block, so eval count = 600 - T,
    the first eval month is block[T], and the last is Dec 2010.
    """
    excess = _synthetic_excess()
    block = _block_months()
    for T in (60, 120, 240):
        res = run_rolling(excess, universe=10, T=T, gamma=3.0)
        assert len(res.dates) == len(block) - T
        assert res.dates[0] == block[T]
        assert res.dates[-1] == EVAL_END
        for s in STRATEGY_ORDER:
            assert res.returns[s].shape == (len(block) - T,)


def test_rolling_all_strategies_finite_when_applicable():
    """With T > N + 2 and gap-free data, every strategy yields finite returns."""
    excess = _synthetic_excess(n_assets=10)
    res = run_rolling(excess, universe=10, T=120, gamma=3.0)
    for s in STRATEGY_ORDER:
        assert np.all(np.isfinite(res.returns[s])), f"{s} has NaNs"


def test_first_eval_month_uses_exactly_preceding_T():
    """The weight for the first eval month depends only on the prior T months.

    Perturbing the data from the first eval month onward must not change d_hat or
    the available-asset count, which are pure functions of the estimation window.
    """
    excess = _synthetic_excess()
    T = 120
    block = _block_months()
    res_a = run_rolling(excess, universe=10, T=T, gamma=3.0)

    first_eval_idx = list(excess.index).index(block[T])
    mutated = excess.copy()
    mutated.iloc[first_eval_idx:] += 10.0  # shift from the first eval month onward
    res_b = run_rolling(mutated, universe=10, T=T, gamma=3.0)

    np.testing.assert_array_equal(res_a.d_hat, res_b.d_hat)
    np.testing.assert_array_equal(res_a.n_assets_used, res_b.n_assets_used)


def test_look_ahead_free_weights_independent_of_future():
    """Shifting the eval-month row by c changes the naive return by exactly c.

    Naive weights are 1/N (sum to 1) and depend on no data, so a +c shift of the
    first eval month's returns raises that month's naive return by exactly c,
    confirming weights do not peek at the eval month.
    """
    excess = _synthetic_excess()
    T = 120
    block = _block_months()
    res = run_rolling(excess, universe=10, T=T, gamma=3.0)
    base_naive = res.returns["naive"][0]

    first_eval_idx = list(excess.index).index(block[T])
    c = 0.5
    mutated = excess.copy()
    mutated.iloc[first_eval_idx] += c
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
