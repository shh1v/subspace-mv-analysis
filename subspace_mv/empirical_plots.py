"""Matplotlib rendering of Figure 6 and the Section 3.2 diagnostic plots.

Numerical logic lives in empirical_experiments.py; this module only renders.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, no display required
import matplotlib.pyplot as plt
import numpy as np

from subspace_mv.empirical_experiments import (
    Figure6Cell,
    RollingResult,
    STRATEGY_LABELS,
    STRATEGY_ORDER,
    dhat_frequency,
    historical_sharpe,
)


def plot_figure6(cells: list[Figure6Cell], path: str | Path) -> None:
    """Figure 6: six panels (25/100 universe x T in {60,120,240}).

    Each panel plots fixed-d subspace Sharpe vs d (solid with markers) and a
    dashed horizontal line at the adaptive (Bai-Ng) subspace Sharpe.
    """
    lookup = {(c.universe, c.T): c for c in cells}
    universes = [25, 100]
    Ts = [60, 120, 240]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row, U in enumerate(universes):
        for col, T in enumerate(Ts):
            ax = axes[row, col]
            c = lookup[(U, T)]
            ax.plot(c.d_values, c.sharpe_by_d, "-o", ms=3, color="black",
                    label="subspace MV (fixed d)")
            ax.axhline(c.adaptive_sharpe, color="red", ls="--", lw=1.5,
                       label="adaptive (Bai-Ng)")
            ax.set_title(f"{U} Portfolios (T={T})")
            ax.set_xlabel("dim(P)")
            ax.set_ylabel("Sharpe Ratio")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dhat_over_time(results: list[RollingResult], path: str | Path) -> None:
    """Diagnostic 1: selected d_hat over the rolling windows, per universe."""
    by_u: dict[int, list[RollingResult]] = {}
    for r in results:
        by_u.setdefault(r.universe, []).append(r)
    universes = sorted(by_u)
    fig, axes = plt.subplots(len(universes), 1, figsize=(11, 4 * len(universes)),
                             squeeze=False)
    for ax, U in zip(axes[:, 0], universes):
        for r in sorted(by_u[U], key=lambda x: x.T):
            x = np.arange(len(r.d_hat))
            ax.plot(x, r.d_hat, lw=1, label=f"T={r.T}")
        ax.axhspan(5, 7, color="gray", alpha=0.15, label="d in [5,7]")
        ax.set_title(f"Selected dimension over time (N={U})")
        ax.set_xlabel("Evaluation month index (Jan 1961 -> Dec 2010)")
        ax.set_ylabel("d_hat")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dhat_frequency(results: list[RollingResult], path: str | Path) -> None:
    """Diagnostic 2: distribution of selected d over the evaluation period."""
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4),
                             squeeze=False)
    for ax, r in zip(axes[0], sorted(results, key=lambda x: (x.universe, x.T))):
        freq = dhat_frequency(r)
        total = sum(freq.values())
        ds = sorted(freq)
        fracs = [freq[d] / total for d in ds]
        colors = ["crimson" if d == 5 else ("orange" if 5 <= d <= 7 else "steelblue")
                  for d in ds]
        ax.bar(ds, fracs, color=colors)
        ax.set_title(f"N={r.universe}, T={r.T}")
        ax.set_xlabel("selected d")
        ax.set_ylabel("frequency")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sharpe_heatmap(table, path: str | Path) -> None:
    """Diagnostic 3: heatmap of Sharpe ratios of all seven strategies across N, T."""
    rows = [f"N={int(row['universe'])}, T={int(row['T'])}" for _, row in table.iterrows()]
    mat = table[STRATEGY_ORDER].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(STRATEGY_ORDER)))
    ax.set_xticklabels([STRATEGY_LABELS[s] for s in STRATEGY_ORDER], rotation=30, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = "NA" if np.isnan(v) else f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if (np.isnan(v) or v < np.nanmean(mat)) else "black",
                    fontsize=8)
    fig.colorbar(im, ax=ax, label="Historical Sharpe ratio")
    ax.set_title("Out-of-sample Sharpe ratios (Jan 1961 - Dec 2010)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cumulative_wealth(results: list[RollingResult], path: str | Path) -> None:
    """Optional diagnostic: cumulative wealth of Sample MV, Naive, Subspace MV.

    Distinct from any figure in the paper. Uses excess returns, so this is the
    wealth of a zero-net-investment overlay and is a diagnostic only.
    """
    show = ["sample", "naive", "subspace"]
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4),
                             squeeze=False)
    for ax, r in zip(axes[0], sorted(results, key=lambda x: (x.universe, x.T))):
        for s in show:
            ret = np.nan_to_num(r.returns[s], nan=0.0)
            wealth = np.cumprod(1.0 + ret)
            ax.plot(np.arange(len(wealth)), wealth, lw=1, label=STRATEGY_LABELS[s])
        ax.set_title(f"N={r.universe}, T={r.T} (diagnostic, not in paper)")
        ax.set_xlabel("Evaluation month index")
        ax.set_ylabel("Cumulative wealth (excess)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
