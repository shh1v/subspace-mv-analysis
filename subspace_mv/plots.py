"""Matplotlib rendering of Figures 2-5. Numerical logic lives in experiments.py."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, no display required
import matplotlib.pyplot as plt
import numpy as np

from subspace_mv.experiments import (
    Figure2Result,
    Figure3Result,
    Figure4Result,
    Figure5Result,
)


def plot_figure2(results: list[Figure2Result], path: str | Path) -> None:
    """Figure 2: relative efficiency vs dim(P) for the six (N, T) cells."""
    Ns = [25, 100]
    Ts = [60, 120, 240]
    fig, axes = plt.subplots(3, 2, figsize=(10, 11))
    lookup = {(r.N, r.T): r for r in results}
    for row, T in enumerate(Ts):
        for col, N in enumerate(Ns):
            ax = axes[row, col]
            r = lookup[(N, T)]
            ax.plot(r.d_values, r.rel_eff, "-o", ms=3, color="black", label="subspace MV")
            ax.axhline(r.naive_rel_eff, color="gray", lw=1.5, label="naive")
            ax.axvline(3, color="red", ls=":", lw=1, alpha=0.6)
            ax.set_title(f"N={N}, T={T}")
            ax.set_xlabel("dim(P)")
            ax.set_ylabel("Relative Efficiency")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_figure3(results: list[Figure3Result], path: str | Path) -> None:
    """Figure 3: Sharpe ratio vs market size for T = 60, 120, 240, 360."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, r in zip(axes.ravel(), sorted(results, key=lambda x: x.T)):
        ax.plot(r.N_values, r.oracle, "-o", color="black", label="true MV (oracle)")
        ax.plot(r.N_values, r.adaptive, "--^", color="red", label="subspace MV")
        ax.plot(r.N_values, r.sample, ":+", color="green", label="sample MV")
        ax.plot(r.N_values, r.naive, "-.x", color="blue", label="naive")
        ax.set_title(f"T={r.T} Months")
        ax.set_xlabel("Number of Assets")
        ax.set_ylabel("Sharpe Ratio")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_figure4(result: Figure4Result, path: str | Path) -> None:
    """Figure 4: left = holdings by asset index; right = subspace vs oracle scatter."""
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12, 5))
    # Left: stems of sample MV (circles) and subspace MV (crosses).
    axl.vlines(result.asset_index, 0, result.sample_holdings, color="black", lw=0.6)
    axl.plot(result.asset_index, result.sample_holdings, "o", ms=3,
             mfc="none", color="black", label="sample MV")
    axl.plot(result.asset_index, result.subspace_holdings, "x", ms=5,
             color="red", label="subspace MV")
    axl.axhline(0, color="black", lw=0.5)
    axl.set_xlabel("Asset Index")
    axl.set_ylabel("Holdings")
    axl.legend(fontsize=8)

    # Right: subspace vs oracle holdings with the 45-degree line.
    axr.plot(result.oracle_holdings, result.subspace_holdings, "o", ms=4, mfc="none",
             color="black")
    lo = min(result.oracle_holdings.min(), result.subspace_holdings.min())
    hi = max(result.oracle_holdings.max(), result.subspace_holdings.max())
    axr.plot([lo, hi], [lo, hi], "-", color="black", lw=1)
    axr.set_xlabel("Holdings by True MV")
    axr.set_ylabel("Holdings by Subspace MV")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_figure5(results: list[Figure5Result], path: str | Path) -> None:
    """Figure 5: log-scale turnover boxplots, subspace vs sample, for each T."""
    results = sorted(results, key=lambda x: x.T)
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 6))
    if len(results) == 1:
        axes = [axes]
    for ax, r in zip(axes, results):
        data = [r.subspace_turnover, r.sample_turnover]
        # Clip non-positive turnover for log scale (identical consecutive weights).
        data = [np.clip(d, 1e-12, None) for d in data]
        ax.boxplot(data, tick_labels=["Subspace MV", "Sample MV"])
        ax.set_yscale("log")
        ax.set_title(f"T={r.T} Months")
        ax.set_ylabel("Turnover")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
