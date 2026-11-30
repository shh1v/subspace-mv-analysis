"""CLI: generate just Figure 6 (the slow fixed-d sweep) and save CSV + PNG.

Separated from run_empirical.py so the expensive six-panel sweep can be run on
its own. Writes progress to stdout after each panel.

    python -m scripts.run_figure6 --data data/empirical --out results_empirical
"""

from __future__ import annotations

import argparse
from pathlib import Path

from subspace_mv.empirical_data import build_dataset, load_processed
from subspace_mv.empirical_experiments import (
    T_WINDOWS,
    figure6_to_dataframe,
    run_figure6_cell,
)
from subspace_mv.empirical_plots import plot_figure6


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Chen & Yuan (2016) Figure 6.")
    p.add_argument("--data", default="data/empirical")
    p.add_argument("--out", default="results_empirical")
    p.add_argument("--gamma", type=float, default=3.0)
    args = p.parse_args()

    if (Path(args.data) / "processed" / "excess_25.csv").exists():
        ds = load_processed(args.data)
    else:
        ds, _ = build_dataset()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cells = []
    for universe, excess in [(25, ds.excess_25), (100, ds.excess_100)]:
        for T in T_WINDOWS:
            print(f"[Figure 6] N={universe}, T={T} ...", flush=True)
            cells.append(run_figure6_cell(excess, universe, T, gamma=args.gamma))
            print(f"    adaptive Sharpe = {cells[-1].adaptive_sharpe:.3f}, "
                  f"peak d = {int(cells[-1].d_values[cells[-1].sharpe_by_d.argmax()])}",
                  flush=True)

    figure6_to_dataframe(cells).to_csv(out / "figure6.csv", index=False)
    plot_figure6(cells, out / "figure6.png")
    print(f"[Figure 6] saved {out/'figure6.csv'} and {out/'figure6.png'}", flush=True)


if __name__ == "__main__":
    main()
