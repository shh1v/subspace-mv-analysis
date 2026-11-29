"""CLI: run the Section 3.1 experiments and save figures + CSV results.

Usage (full reproduction):
    python scripts/run_experiments.py --calib data/ff_calibration.json --out results

Use --quick for a fast smoke run with small repetition counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from subspace_mv.factor_data import load_calibration
from subspace_mv.experiments import (
    figure2_to_dataframe,
    figure3_to_dataframe,
    run_dhat_frequency,
    run_figure2_cell,
    run_figure3_cell,
    run_figure4,
    run_figure5,
)
from subspace_mv.plots import plot_figure2, plot_figure3, plot_figure4, plot_figure5

# Figure 3 market-size grid. The Section 3.1 prose lists N in {25, 100}, but the
# plotted Figure 3 grid spans ~{25, 50, 75, 100, 125} (see REPLICATION.md).
FIG3_N_GRID = [25, 50, 75, 100, 125]
FIG3_T_GRID = [60, 120, 240, 360]


def main() -> None:
    p = argparse.ArgumentParser(description="Run Chen & Yuan (2016) Section 3.1 experiments.")
    p.add_argument("--calib", default="data/ff_calibration.json")
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=20240517)
    p.add_argument("--reps-fig2", type=int, default=1000)
    p.add_argument("--reps-fig3", type=int, default=200)
    p.add_argument("--reps-dhat", type=int, default=1000)
    p.add_argument("--fig5-eval-months", type=int, default=600)
    p.add_argument("--quick", action="store_true", help="tiny rep counts for smoke testing")
    args = p.parse_args()

    if args.quick:
        args.reps_fig2 = 20
        args.reps_fig3 = 10
        args.reps_dhat = 50
        args.fig5_eval_months = 60

    calib = load_calibration(args.calib)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- Figure 2 -------------------------------------------------------- #
    print(f"[Figure 2] {args.reps_fig2} reps x 6 cells ...")
    fig2 = []
    for i, (N, T) in enumerate([(25, 60), (100, 60), (25, 120),
                                (100, 120), (25, 240), (100, 240)]):
        print(f"  cell N={N}, T={T}")
        fig2.append(run_figure2_cell(N, T, calib, args.reps_fig2, seed=args.seed + i))
    df2 = figure2_to_dataframe(fig2)
    df2.to_csv(out / "figure2.csv", index=False)
    plot_figure2(fig2, out / "figure2.png")
    peaks = {f"N={r.N},T={r.T}": int(r.d_values[r.rel_eff.argmax()]) for r in fig2}
    print("  peak d per cell:", peaks)

    # ---- Adaptive d_hat frequency (paper reports 953/1000 near d=3) ------ #
    print(f"[d_hat frequency] {args.reps_dhat} reps (N=100, T=120) ...")
    dhat_counts = run_dhat_frequency(100, 120, calib, args.reps_dhat, seed=args.seed + 100)
    (out / "dhat_frequency.json").write_text(json.dumps(dhat_counts, indent=2))
    print("  d_hat counts:", dhat_counts)

    # ---- Figure 3 -------------------------------------------------------- #
    print(f"[Figure 3] {args.reps_fig3} reps x {len(FIG3_T_GRID)} T x "
          f"{len(FIG3_N_GRID)} N ...")
    fig3 = []
    for i, T in enumerate(FIG3_T_GRID):
        print(f"  T={T}")
        fig3.append(run_figure3_cell(T, FIG3_N_GRID, calib, args.reps_fig3,
                                     seed=args.seed + 200 + i))
    df3 = figure3_to_dataframe(fig3)
    df3.to_csv(out / "figure3.csv", index=False)
    plot_figure3(fig3, out / "figure3.png")

    # ---- Figure 4 -------------------------------------------------------- #
    print("[Figure 4] N=100, T=120 single representative draw ...")
    fig4 = run_figure4(calib, N=100, T=120, seed=args.seed + 300)
    pd.DataFrame(
        {
            "asset_index": fig4.asset_index,
            "sample": fig4.sample_holdings,
            "subspace": fig4.subspace_holdings,
            "oracle": fig4.oracle_holdings,
        }
    ).to_csv(out / "figure4.csv", index=False)
    plot_figure4(fig4, out / "figure4.png")
    print(f"  selected d_hat = {fig4.d_hat}")

    # ---- Figure 5 -------------------------------------------------------- #
    print(f"[Figure 5] rolling turnover, {args.fig5_eval_months} eval months ...")
    fig5 = []
    for i, T in enumerate([120, 240]):
        print(f"  T={T}")
        fig5.append(run_figure5(calib, T, N=100, n_eval_months=args.fig5_eval_months,
                                seed=args.seed + 400 + i))
    rows = []
    for r in fig5:
        for v in r.subspace_turnover:
            rows.append({"T": r.T, "rule": "subspace", "turnover": v})
        for v in r.sample_turnover:
            rows.append({"T": r.T, "rule": "sample", "turnover": v})
    pd.DataFrame(rows).to_csv(out / "figure5.csv", index=False)
    plot_figure5(fig5, out / "figure5.png")
    for r in fig5:
        print(f"  T={r.T} median turnover: subspace={r.subspace_turnover.mean():.4g}, "
              f"sample={r.sample_turnover.mean():.4g}")

    print(f"Done. Results in {out.resolve()}")


if __name__ == "__main__":
    main()
