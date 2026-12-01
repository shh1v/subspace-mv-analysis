"""Rolling-window engine, Table 1, Figure 6 and diagnostics (Chen & Yuan Section 3.2).

Rolling methodology (Section 3.2, following DeMiguel et al. 2009):
  - Evaluation period: Jan 1961 - Dec 2010 (600 months).
  - Estimation windows T in {60, 120, 240}.
  - At evaluation month t, estimate weights from the preceding T months
    r[t-T], ..., r[t-1] only (strictly no look-ahead), then apply them to month t's
    excess returns to get the realized portfolio return.
  - Historical Sharpe ratio = mean(returns) / std(returns, ddof=1); NOT annualized.

Unrestricted long/short; no transaction costs, leverage limits, or extra
normalization. Weights are applied to raw (non-normalized) excess returns:
r_p,t = w' r_t, matching the paper's recorded-return convention.

Missing-data handling for the 100-portfolio universe. Some size/book-to-market
cells have missing early history. At each window we use the subset of assets that
have complete returns over BOTH the estimation window and the evaluation month;
N is the count of available assets in that window. This is the standard treatment
and never divides by a missing value. The 25-portfolio set has no missing values.

Applicability. The covariance-inverse strategies (Sample MV uses a pseudoinverse
and is always defined; PJ/KZ/S&N/KZ&N require T > N + 2). When a strategy is not
applicable for a window it contributes NaN for that month, and if it is
inapplicable across the whole evaluation its Sharpe is reported as NA -- exactly
reproducing the paper's NA entries for N=100, T=60.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from subspace_mv.empirical_data import EVAL_END, EVAL_START
from subspace_mv.empirical_portfolios import (
    cov_ddof1,
    jorion_pj,
    kan_zhou,
    naive_weights,
    sample_mv,
    tu_zhou_kzn,
    tu_zhou_sn,
)
from subspace_mv.portfolios import (
    GAMMA_EMP,
    estimate_num_factors,
    sample_moments,
    subspace_mv,
)

T_WINDOWS = (60, 120, 240)
K_MAX = 8


# --------------------------------------------------------------------------- #
# Historical Sharpe
# --------------------------------------------------------------------------- #
def historical_sharpe(returns: np.ndarray) -> float:
    """SR = mean / sample-std (ddof=1), NOT annualized (Chen & Yuan Section 3.2).

    NaN months (strategy inapplicable in a window) are dropped before computing.
    Returns NaN if no finite returns remain.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(r.mean() / sd)


# --------------------------------------------------------------------------- #
# Rolling window over one universe / one T
# --------------------------------------------------------------------------- #
@dataclass
class RollingResult:
    """Realized monthly returns per strategy and the selected d_hat path."""

    universe: int  # 25 or 100
    T: int
    gamma: float
    dates: np.ndarray  # (600,) YYYYMM evaluation months
    returns: dict[str, np.ndarray]  # strategy -> (600,) realized excess returns (NaN if N/A)
    d_hat: np.ndarray  # (600,) selected subspace dimension each month
    n_assets_used: np.ndarray  # (600,) available-asset count per window


STRATEGY_ORDER = ["sample", "naive", "sn", "kz", "kzn", "pj", "subspace"]
STRATEGY_LABELS = {
    "sample": "Sample MV",
    "naive": "Naive",
    "sn": "S&N",
    "kz": "KZ",
    "kzn": "KZ&N",
    "pj": "PJ",
    "subspace": "Subspace MV",
}


def _available_mask(window: np.ndarray, eval_row: np.ndarray) -> np.ndarray:
    """Assets with complete data over the estimation window and the eval month."""
    return (~np.isnan(window).any(axis=0)) & (~np.isnan(eval_row))


def run_rolling(
    excess: pd.DataFrame,
    universe: int,
    T: int,
    gamma: float = GAMMA_EMP,
    k_max: int = K_MAX,
    d_fixed: int | None = None,
) -> RollingResult:
    """Run the rolling-window evaluation for one universe and one window length T.

    The 50-year block is Jan 1961 - Dec 2010 (600 months). The T-month estimation
    window is drawn from WITHIN that block (Chen & Yuan 2016, Section 3.2 /
    DeMiguel et al. 2009): the first investable month is the (T+1)-th month of the
    block, so the evaluation period runs from block-month T through Dec 2010 and
    SHRINKS as T grows (T=60 -> 540 eval months, T=120 -> 480, T=240 -> 360).
    Estimation uses r[t-T], ..., r[t-1] within the block only (no look-ahead, no
    pre-1961 history). If d_fixed is given the subspace strategy uses that fixed d
    (capped at the rank limit min(N_avail, T-1)); else d is chosen by Bai-Ng.
    """
    all_months = np.asarray(excess.index)
    data_all = excess.to_numpy(dtype=float)
    idx = {m: i for i, m in enumerate(all_months)}
    # Restrict to the 50-year block; the estimation window lives inside it.
    block_months = all_months[(all_months >= EVAL_START) & (all_months <= EVAL_END)]
    block_start = idx[block_months[0]]
    data = data_all[block_start : block_start + len(block_months)]  # (600, N) block
    eval_months = block_months[T:]  # first investable month is block index T

    returns = {s: np.full(len(eval_months), np.nan) for s in STRATEGY_ORDER}
    d_hat_path = np.zeros(len(eval_months), dtype=int)
    n_used = np.zeros(len(eval_months), dtype=int)

    for k in range(len(eval_months)):
        t = T + k  # block index of the evaluation month
        window = data[t - T : t]  # strictly preceding T months within the block
        eval_row = data[t]
        mask = _available_mask(window, eval_row)
        N = int(mask.sum())
        n_used[k] = N
        win = window[:, mask]
        r_next = eval_row[mask]

        mu_hat, S1 = sample_moments(win)
        S1 = cov_ddof1(win)  # ensure 2-D ddof=1 covariance

        # B. Naive -- always defined.
        returns["naive"][k] = naive_weights(N) @ r_next

        # A. Sample MV -- pseudoinverse, always defined.
        w = sample_mv(mu_hat, S1, gamma)
        returns["sample"][k] = w @ r_next

        # C. Subspace MV -- fixed d or adaptive Bai-Ng; cap d at rank limit.
        rank_cap = min(N, T - 1)
        if d_fixed is None:
            d_hat, _ = estimate_num_factors(S1, T, k_max=k_max)
            d_use = min(d_hat, rank_cap)
            d_hat_path[k] = d_hat
        else:
            d_use = min(d_fixed, rank_cap)
            d_hat_path[k] = d_use
        if d_use >= 1:
            w = subspace_mv(mu_hat, S1, d_use, gamma=gamma)
            returns["subspace"][k] = w @ r_next

        # D-G. Covariance-inverse strategies require T > N + 2.
        if T > N + 2:
            w = jorion_pj(mu_hat, S1, T, N, gamma)
            returns["pj"][k] = w @ r_next
            w = kan_zhou(mu_hat, S1, T, N, gamma)
            returns["kz"][k] = w @ r_next
            w, _ = tu_zhou_sn(mu_hat, S1, T, N, gamma)
            returns["sn"][k] = w @ r_next
            w, _ = tu_zhou_kzn(mu_hat, S1, T, N, gamma)
            returns["kzn"][k] = w @ r_next
        # else: PJ/KZ/S&N/KZ&N stay NaN (NA entries, e.g. N=100 T=60).

    return RollingResult(
        universe=universe,
        T=T,
        gamma=gamma,
        dates=eval_months,
        returns=returns,
        d_hat=d_hat_path,
        n_assets_used=n_used,
    )


# --------------------------------------------------------------------------- #
# Table 1
# --------------------------------------------------------------------------- #
PUBLISHED_TABLE1 = {
    # (universe, T): {strategy: published Sharpe or None for NA}
    (25, 60): {"sample": 0.21, "naive": 0.13, "sn": 0.21, "kz": 0.21, "kzn": 0.21, "pj": 0.22, "subspace": 0.25},
    (25, 120): {"sample": 0.32, "naive": 0.14, "sn": 0.33, "kz": 0.33, "kzn": 0.33, "pj": 0.33, "subspace": 0.30},
    (25, 240): {"sample": 0.36, "naive": 0.15, "sn": 0.36, "kz": 0.36, "kzn": 0.36, "pj": 0.35, "subspace": 0.35},
    (100, 60): {"sample": 0.13, "naive": 0.13, "sn": None, "kz": None, "kzn": None, "pj": None, "subspace": 0.16},
    (100, 120): {"sample": 0.10, "naive": 0.14, "sn": 0.14, "kz": 0.10, "kzn": 0.12, "pj": 0.08, "subspace": 0.23},
    (100, 240): {"sample": 0.22, "naive": 0.15, "sn": 0.24, "kz": 0.25, "kzn": 0.26, "pj": 0.25, "subspace": 0.25},
}


def table1_row(result: RollingResult) -> dict[str, float]:
    """Historical Sharpe per strategy for one (universe, T) rolling result."""
    return {s: historical_sharpe(result.returns[s]) for s in STRATEGY_ORDER}


def build_table1(results: list[RollingResult]) -> pd.DataFrame:
    """Assemble the reproduced Table 1 (rows = universe x T, cols = strategies)."""
    rows = []
    for r in results:
        srs = table1_row(r)
        rows.append({"universe": r.universe, "T": r.T, **srs})
    df = pd.DataFrame(rows)
    df = df[["universe", "T", *STRATEGY_ORDER]]
    return df


def compare_to_published(table: pd.DataFrame) -> pd.DataFrame:
    """Long-format comparison of reproduced vs published Sharpe with abs diff."""
    rows = []
    for _, row in table.iterrows():
        key = (int(row["universe"]), int(row["T"]))
        pub = PUBLISHED_TABLE1[key]
        for s in STRATEGY_ORDER:
            repro = row[s]
            published = pub[s]
            if published is None:
                diff = np.nan if np.isnan(repro) else np.nan  # NA expected
                na_match = bool(np.isnan(repro))
            else:
                diff = abs(repro - published) if np.isfinite(repro) else np.nan
                na_match = np.isfinite(repro)
            rows.append(
                {
                    "universe": key[0],
                    "T": key[1],
                    "strategy": STRATEGY_LABELS[s],
                    "reproduced": repro,
                    "published": published,
                    "abs_diff": diff,
                    "applicability_match": na_match if published is None else None,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figure 6: Sharpe vs d for fixed-d subspace, plus adaptive benchmark
# --------------------------------------------------------------------------- #
@dataclass
class Figure6Cell:
    universe: int
    T: int
    d_values: np.ndarray
    sharpe_by_d: np.ndarray  # fixed-d subspace Sharpe at each d
    adaptive_sharpe: float  # dashed horizontal benchmark
    gamma: float


# Displayed d-axis per universe (Chen & Yuan Figure 6): 25 -> 1..25; 100 -> 1..60.
FIG6_DMAX = {25: 25, 100: 60}


def run_figure6_cell(
    excess: pd.DataFrame, universe: int, T: int, gamma: float = GAMMA_EMP,
    k_max: int = K_MAX,
) -> Figure6Cell:
    """One Figure 6 panel: fixed-d subspace Sharpe vs d, with adaptive benchmark.

    For each displayed d we run a full rolling evaluation with that fixed d; d is
    internally capped per window at the positive-eigenvalue/rank limit
    min(N_avail, T-1), so the plotted axis may extend to 60 while evaluated
    dimensions respect the rank limit for N=100, T=60.
    """
    d_max = FIG6_DMAX[universe]
    d_values = np.arange(1, d_max + 1)
    sharpe_by_d = np.full(len(d_values), np.nan)
    for i, d in enumerate(d_values):
        res = run_rolling(excess, universe, T, gamma=gamma, k_max=k_max, d_fixed=int(d))
        sharpe_by_d[i] = historical_sharpe(res.returns["subspace"])
    adaptive = run_rolling(excess, universe, T, gamma=gamma, k_max=k_max, d_fixed=None)
    adaptive_sharpe = historical_sharpe(adaptive.returns["subspace"])
    return Figure6Cell(
        universe=universe,
        T=T,
        d_values=d_values,
        sharpe_by_d=sharpe_by_d,
        adaptive_sharpe=adaptive_sharpe,
        gamma=gamma,
    )


def figure6_to_dataframe(cells: list[Figure6Cell]) -> pd.DataFrame:
    """Flatten Figure 6 cells into a tidy long DataFrame."""
    rows = []
    for c in cells:
        for d, sr in zip(c.d_values, c.sharpe_by_d):
            rows.append(
                {"universe": c.universe, "T": c.T, "d": int(d), "sharpe": sr,
                 "adaptive_sharpe": c.adaptive_sharpe}
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Diagnostics: d_hat path, selection frequency
# --------------------------------------------------------------------------- #
def dhat_frequency(result: RollingResult) -> dict[int, int]:
    """Count of selected d_hat over the rolling evaluation period."""
    vals, counts = np.unique(result.d_hat, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, counts)}
