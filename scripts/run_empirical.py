"""CLI: run the Chen & Yuan (2016) Section 3.2 empirical experiments.

Reproduces Figure 6, Table 1, and the diagnostic plots over Jan 1961 - Dec 2010.

Typical use (downloads data on first run if --data not already populated):
    python scripts/download_data.py --out data/empirical
    python scripts/run_empirical.py --data data/empirical --out results_empirical

Use --gamma to change the risk-aversion baseline (default 3). --quick skips the
(slow) Figure 6 fixed-d sweep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from subspace_mv.empirical_data import build_dataset, load_processed
from subspace_mv.empirical_experiments import (
    STRATEGY_ORDER,
    T_WINDOWS,
    build_table1,
    compare_to_published,
    dhat_frequency,
    figure6_to_dataframe,
    run_figure6_cell,
    run_rolling,
)
from subspace_mv.empirical_plots import (
    plot_cumulative_wealth,
    plot_dhat_frequency,
    plot_dhat_over_time,
    plot_figure6,
    plot_sharpe_heatmap,
)


def _load_data(data_dir: str | None):
    """Load processed data if present, else download fresh."""
    if data_dir and (Path(data_dir) / "processed" / "excess_25.csv").exists():
        print(f"[data] loading processed data from {data_dir}")
        return load_processed(data_dir)
    print("[data] downloading Fama-French datasets ...")
    ds, _ = build_dataset()
    return ds


def main() -> None:
    p = argparse.ArgumentParser(description="Run Chen & Yuan (2016) Section 3.2 experiments.")
    p.add_argument("--data", default="data/empirical", help="processed-data directory")
    p.add_argument("--out", default="results_empirical")
    p.add_argument("--gamma", type=float, default=3.0)
    p.add_argument("--sensitivity-gammas", type=float, nargs="*", default=[1.0, 5.0],
                   help="extra gammas for the combination-strategy sensitivity table")
    p.add_argument("--quick", action="store_true",
                   help="skip the slow Figure 6 fixed-d sweep")
    args = p.parse_args()

    ds = _load_data(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    universes = [(25, ds.excess_25), (100, ds.excess_100)]

    # ---- Rolling results (Table 1 baseline at gamma) --------------------- #
    print(f"[rolling] baseline gamma={args.gamma}")
    results = []
    for U, excess in universes:
        for T in T_WINDOWS:
            print(f"  N={U}, T={T}")
            results.append(run_rolling(excess, U, T, gamma=args.gamma))

    # ---- Table 1 --------------------------------------------------------- #
    table = build_table1(results)
    table.to_csv(out / "table1.csv", index=False)
    comparison = compare_to_published(table)
    comparison.to_csv(out / "table1_comparison.csv", index=False)
    print("\n=== Reproduced Table 1 (historical Sharpe) ===")
    print(table.round(3).to_string(index=False))
    # Formatted text table.
    _write_formatted_table1(table, out / "table1.txt")

    # ---- Machine-readable rolling results + d_hat records --------------- #
    _save_rolling_records(results, out)

    # ---- Diagnostics plots ---------------------------------------------- #
    print("[plots] diagnostics")
    plot_dhat_over_time(results, out / "diag_dhat_over_time.png")
    plot_dhat_frequency(results, out / "diag_dhat_frequency.png")
    plot_sharpe_heatmap(table, out / "diag_sharpe_heatmap.png")
    plot_cumulative_wealth(results, out / "diag_cumulative_wealth.png")

    # d_hat frequency JSON (highlight d=5 and 5-7 band).
    dhat_json = {}
    for r in results:
        freq = dhat_frequency(r)
        total = sum(freq.values())
        dhat_json[f"N={r.universe},T={r.T}"] = {
            "counts": freq,
            "frac_d5": freq.get(5, 0) / total,
            "frac_d5_7": sum(freq.get(d, 0) for d in (5, 6, 7)) / total,
        }
    (out / "dhat_selection.json").write_text(json.dumps(dhat_json, indent=2))

    # ---- Sensitivity: gamma = 1, 5 for combination strategies ----------- #
    print("[sensitivity] combination-strategy gammas:", args.sensitivity_gammas)
    sens_rows = []
    for g in args.sensitivity_gammas:
        for U, excess in universes:
            for T in T_WINDOWS:
                r = run_rolling(excess, U, T, gamma=g)
                row = {"gamma": g, "universe": U, "T": T}
                for s in STRATEGY_ORDER:
                    from subspace_mv.empirical_experiments import historical_sharpe
                    row[s] = historical_sharpe(r.returns[s])
                sens_rows.append(row)
    pd.DataFrame(sens_rows).to_csv(out / "gamma_sensitivity.csv", index=False)

    # ---- Figure 6 -------------------------------------------------------- #
    if not args.quick:
        print("[Figure 6] fixed-d sweep (slow) ...")
        cells = []
        for U, excess in universes:
            for T in T_WINDOWS:
                print(f"  N={U}, T={T}")
                cells.append(run_figure6_cell(excess, U, T, gamma=args.gamma))
        figure6_to_dataframe(cells).to_csv(out / "figure6.csv", index=False)
        plot_figure6(cells, out / "figure6.png")
    else:
        print("[Figure 6] skipped (--quick)")

    print(f"\nDone. Results in {out.resolve()}")


def _write_formatted_table1(table: pd.DataFrame, path: Path) -> None:
    """Write a human-readable aligned Table 1 (NA for inapplicable cells)."""
    from subspace_mv.empirical_experiments import STRATEGY_LABELS
    lines = []
    header = f"{'Universe':<14}{'T':>5}  " + "".join(
        f"{STRATEGY_LABELS[s]:>12}" for s in STRATEGY_ORDER
    )
    lines.append(header)
    for _, row in table.iterrows():
        cells = []
        for s in STRATEGY_ORDER:
            v = row[s]
            cells.append("NA".rjust(12) if (isinstance(v, float) and np.isnan(v))
                         else f"{v:>12.2f}")
        lines.append(f"{int(row['universe']):<14}{int(row['T']):>5}  " + "".join(cells))
    path.write_text("\n".join(lines))


def _save_rolling_records(results, out: Path) -> None:
    """Save per-month realized returns, d_hat and available-asset counts."""
    frames = []
    for r in results:
        df = pd.DataFrame({"date": r.dates, "universe": r.universe, "T": r.T,
                           "d_hat": r.d_hat, "n_assets_used": r.n_assets_used})
        for s, arr in r.returns.items():
            df[f"ret_{s}"] = arr
        frames.append(df)
    pd.concat(frames, ignore_index=True).to_csv(out / "rolling_returns.csv", index=False)


if __name__ == "__main__":
    main()
