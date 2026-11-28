"""Simulation-level regression tests against Chen & Yuan (2016) published findings.

These are Monte Carlo tests: they use moderate repetition counts and tolerance
bands (not exact equality). Marked ``slow`` so the fast unit suite stays quick.
No expected outputs are hardcoded into the simulation itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from subspace_mv.experiments import (
    run_dhat_frequency,
    run_figure2_cell,
    run_figure3_cell,
    run_figure5,
)

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "N,T", [(25, 60), (100, 60), (25, 120), (100, 120), (25, 240), (100, 240)]
)
def test_figure2_peak_near_three(calibration, N, T):
    """Figure 2: averaged relative efficiency peaks at (or adjacent to) d=3."""
    r = run_figure2_cell(N, T, calibration, n_reps=200, seed=1234)
    peak_d = int(r.d_values[r.rel_eff.argmax()])
    assert peak_d in (2, 3, 4), f"peak at d={peak_d} for N={N}, T={T}"
    # Subspace optimum beats naive diversification (key qualitative claim).
    assert r.rel_eff.max() > r.naive_rel_eff


def test_adaptive_dhat_mostly_three(calibration):
    """Adaptive Bai-Ng criterion selects d=3 the large majority of the time.

    The paper reports 953/1000 near d=3 at N=100, T=120. We require a strong
    majority (>= 0.80) under the comparable configuration, with MC tolerance.
    """
    counts = run_dhat_frequency(100, 120, calibration, n_reps=300, seed=555)
    total = sum(counts.values())
    frac_three = counts.get(3, 0) / total
    assert frac_three >= 0.80, f"d_hat=3 fraction {frac_three:.3f}, counts={counts}"


def test_figure3_sharpe_ordering(calibration):
    """Figure 3: oracle >= subspace > naive, and subspace > sample for large N/T."""
    r = run_figure3_cell(120, [25, 50, 100], calibration, n_reps=100, seed=777)
    # Oracle dominates subspace at every market size.
    assert np.all(r.oracle + 1e-9 >= r.adaptive)
    # Subspace beats naive everywhere.
    assert np.all(r.adaptive > r.naive)
    # Sample MV degrades: at the largest N it trails subspace clearly.
    assert r.adaptive[-1] > r.sample[-1]


def test_figure5_subspace_more_stable(calibration):
    """Figure 5: subspace turnover is far lower than sample turnover."""
    r = run_figure5(calibration, T=120, N=100, n_eval_months=120, seed=999)
    assert np.median(r.subspace_turnover) < np.median(r.sample_turnover)
    # The gap is large (orders of magnitude), as the log-scale boxplots show.
    assert np.median(r.sample_turnover) > 10 * np.median(r.subspace_turnover)
