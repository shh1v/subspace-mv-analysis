# subspace-mv-analysis

Replication of the simulation experiments (Section 3.1, Figures 2–5) from

> Jiaqin Chen and Ming Yuan (2016), *Efficient Portfolio Selection in a Large
> Market*, Journal of Financial Econometrics 14(3): 496–524.

Scope is the simulation study only. The real-data experiments of Section 3.2 are
not implemented.

## What is reproduced

| Figure | Content | Script output |
| ------ | ------- | ------------- |
| 2 | Relative efficiency `s(w_d)/s(w*)` vs `dim(P)` for N∈{25,100}, T∈{60,120,240}, 1000 reps; naive overlay | `results/figure2.png`, `figure2.csv` |
| 3 | Population Sharpe of oracle / adaptive-subspace / sample / naive vs market size for T∈{60,120,240,360} | `results/figure3.png`, `figure3.csv` |
| 4 | Holdings for one N=100, T=120 draw: sample vs subspace, and subspace vs oracle | `results/figure4.png`, `figure4.csv` |
| 5 | Log-scale turnover boxplots over a 50-year rolling evaluation, T∈{120,240}, N=100 | `results/figure5.png`, `figure5.csv` |

The adaptive `d̂` selection frequency (paper: 953/1000 at d=3) is written to
`results/dhat_frequency.json`.

## Method summary

Returns follow the three-factor model `r_t = α + B f_t + ε_t` (Eq. 8):

- **Factors** (Mkt-RF, SMB, HML) are multivariate normal, calibrated from
  Kenneth French monthly factor data, July 1963 – August 2007 inclusive
  (530 months). Source: the
  [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
  file `F-F_Research_Data_Factors_CSV.zip`.
- **Loadings** per asset: market ~ U(0.9, 1.2), SMB ~ U(−0.3, 1.4),
  HML ~ U(−0.5, 0.9), drawn independently.
- **Idiosyncratic covariance** `Σ_ε` is diagonal with entries ~ U(0.10, 0.30).
- **Per-asset alpha** `α` (Jensen's pricing error, Eq. 9) ~ U(−0.01, 0.01)
  percent/month by default; it enters only the mean. This makes the Figure 3
  oracle Sharpe rise with `N` as in the paper. Pass `alpha_range=(0.0, 0.0)` for
  the theory-faithful α = 0 case. See [`REPLICATION.md`](REPLICATION.md) §4.2.
- **Population moments**: `μ = α + B μ_f`, `Σ = B Σ_f Bᵀ + Σ_ε`.

Two corrections were needed to match the published figures, both documented in
[`REPLICATION.md`](REPLICATION.md): capping Figure 2's `d`-range to the paper's
plotted limits to remove a singular-covariance cliff (§4.1), and the per-asset
alpha above (§4.2). Figure 3 also exposes a `report_decimals` knob that explains
the paper's "stepped" oracle as a reporting-resolution artifact (§4.3).

Portfolio rules: population (oracle) Markowitz, sample Markowitz (Moore–Penrose
pseudoinverse), naive 1/N, subspace MV on the leading `d` eigenvectors of the
sample covariance (Eq. 6 / Section 1), and an adaptive subspace rule that picks
`d` with the corrected Bai–Ng ICp1 criterion (`k_max = 8`). Sharpe ratios are
always evaluated on the **true population moments**.

Units, the residual-variance-vs-volatility question, and other conventions are
discussed in [`REPLICATION.md`](REPLICATION.md).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
pip install -e .
```

## Reproduce everything

```bash
# 1. Download and calibrate the French three-factor distribution.
python scripts/calibrate.py --out data/ff_calibration.json

# 2. Run all Section 3.1 experiments (figures + CSVs in results/).
python scripts/run_experiments.py --calib data/ff_calibration.json --out results

# Fast smoke run with tiny repetition counts:
python scripts/run_experiments.py --calib data/ff_calibration.json --out results --quick
```

Key CLI flags: `--seed`, `--reps-fig2`, `--reps-fig3`, `--reps-dhat`,
`--fig5-eval-months`.

## Tests

```bash
pytest -m "not slow"   # fast unit tests (formulas, shapes, moments, Bai-Ng)
pytest -m slow         # Monte Carlo regression tests against the paper
pytest                 # everything
```

Tests run offline: they use `data/ff_calibration.json` if present, otherwise a
synthetic stand-in calibration.

## Layout

```
subspace_mv/
  factor_data.py    French data download, parsing, calibration
  simulate.py       three-factor model, population moments
  portfolios.py     portfolio rules, Sharpe, corrected Bai-Ng criterion
  experiments.py    Monte Carlo logic for Figures 2-5
  plots.py          matplotlib rendering
scripts/
  calibrate.py      calibration CLI
  run_experiments.py experiment-runner CLI
tests/              pytest unit + simulation-level regression suite
```
