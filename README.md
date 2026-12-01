# subspace-mv-analysis

Replication of both numerical studies in

> Jiaqin Chen and Ming Yuan (2016), *Efficient Portfolio Selection in a Large
> Market*, Journal of Financial Econometrics 14(3): 496–524.

- **Section 3.1** — the three-factor simulation study (Figures 2–5).
- **Section 3.2** — the Fama–French empirical study (Figure 6 and Table 1),
  comparing seven portfolio rules out of sample.

Full methodology, conventions, and a reproduced-vs-published comparison are in
[`REPLICATION.md`](REPLICATION.md). Priority is scientific fidelity and a correct
rolling-window implementation; no parameter is tuned to match the paper.

---

## Section 3.1 — simulations

### What is reproduced

| Figure | Content | Output |
| ------ | ------- | ------ |
| 2 | Relative efficiency `s(w_d)/s(w*)` vs `dim(P)` for N∈{25,100}, T∈{60,120,240}; naive overlay | `results/figure2.{png,csv}` |
| 3 | Population Sharpe of oracle / adaptive-subspace / sample / naive vs market size for T∈{60,120,240,360} | `results/figure3.{png,csv}` |
| 4 | Holdings for one N=100, T=120 draw: sample vs subspace, and subspace vs oracle | `results/figure4.{png,csv}` |
| 5 | Log-scale turnover boxplots over a 50-year rolling evaluation, T∈{120,240}, N=100 | `results/figure5.{png,csv}` |

The adaptive `d̂` selection frequency is written to `results/dhat_frequency.json`.

### Method summary

Returns follow the three-factor model `r_t = α + B f_t + ε_t` (Eq. 8). Factors
(Mkt-RF, SMB, HML) are multivariate normal, calibrated from Kenneth French monthly
factor data (July 1963 – August 2007). Loadings per asset are market ~ U(0.9, 1.2),
SMB ~ U(−0.3, 1.4), HML ~ U(−0.5, 0.9); `Σ_ε` is diagonal with entries ~ U(0.10,
0.30); a small per-asset alpha (~ U(−0.01, 0.01) %/month) enters only the mean so the
Figure 3 oracle rises with N. Population moments are `μ = α + B μ_f`,
`Σ = B Σ_f Bᵀ + Σ_ε`. Portfolio rules: oracle Markowitz, sample Markowitz
(pseudoinverse), naive 1/N, subspace MV on the leading `d` eigenvectors, and an
adaptive rule that picks `d` with the corrected Bai–Ng ICp1 (`k_max = 8`). Sharpe
ratios are evaluated on the **true population moments**. Details, including the two
corrections needed to match the figures, are in `REPLICATION.md` Part A.

### Run

```bash
# 1. Calibrate the French three-factor distribution (writes data/ff_calibration.json).
python scripts/calibrate.py --out data/ff_calibration.json

# 2. Run all Section 3.1 experiments (figures + CSVs in results/).
python scripts/run_experiments.py --calib data/ff_calibration.json --out results

# Fast smoke run:
python scripts/run_experiments.py --calib data/ff_calibration.json --out results --quick
```

Flags: `--seed`, `--reps-fig2`, `--reps-fig3`, `--reps-dhat`, `--fig5-eval-months`.

---

## Section 3.2 — empirical illustrations

### What is reproduced

| Output | Content |
| ------ | ------- |
| `results_empirical/figure6.{png,csv}` | Figure 6: six panels (25/100 universe × T∈{60,120,240}) of subspace-MV Sharpe vs `dim(P)` with the adaptive Bai–Ng benchmark |
| `results_empirical/table1.{csv,txt}` | Table 1: historical out-of-sample Sharpe of the seven rules |
| `results_empirical/table1_comparison.csv` | reproduced vs published Table 1, with absolute differences |
| `results_empirical/diag_*.png` | diagnostics: `d̂` over time, `d̂` frequency, Sharpe heatmap, cumulative wealth |
| `results_empirical/dhat_selection.json` | `d̂` counts and the d=5 / d∈[5,7] fractions per cell |
| `results_empirical/gamma_sensitivity.csv` | Sharpe at γ ∈ {1, 3, 5} |
| `results_empirical/rolling_returns.csv` | per-month realized returns, `d̂`, and available-asset counts |

### The seven strategies

Sample MV, Naive (1/N), Subspace MV (adaptive `d`), PJ (Jorion 1986), KZ (Kan–Zhou
2007), S&N (Tu–Zhou 2011: sample MV + 1/N), KZ&N (Tu–Zhou 2011: KZ + 1/N). Covariance
conventions `S_{T-1}` (ddof=1), `S_T` (ML), and `S_tilde = (T-1)/(T-N-2)·S_{T-1}` are
centralized and tested. The covariance-inverse rules (PJ/KZ/S&N/KZ&N) require
`T > N + 2`; where that fails (N=100, T=60) they are reported as NA, exactly as in
the paper. See `REPLICATION.md` Part B §9 for every formula.

### Method summary

- **Data.** Kenneth French 25 (5×5) and 100 (10×10) size/book-to-market portfolios,
  **equal-weighted** monthly returns, plus the RF series. Converted to decimals;
  excess = return − RF. Clipped at Dec 2010.
- **Rolling window.** The 50-year block is Jan 1961 – Dec 2010 (600 months). The
  T-month estimation window is drawn from *within* the block, so the evaluation
  period shrinks with T (T=60 → 540 months, T=120 → 480, T=240 → 360). At each month,
  estimate from the preceding T months only (no look-ahead), apply to the current
  month's excess returns. Historical `SR = mean/std` (ddof=1), **not** annualized.
  Unrestricted long/short, no costs.
- **Missing data.** The 25-set is complete; the 100-set has sparse early history, so
  each window uses the subset of assets with complete data (87–100 available).

### Run

```bash
# 1. Download and preprocess the Fama-French datasets (raw + processed + provenance).
python -m scripts.download_data --out data/empirical

# 2. Table 1, diagnostics, gamma sensitivity, and (slow) Figure 6.
python -m scripts.run_empirical --data data/empirical --out results_empirical

#    Skip the slow Figure 6 sweep:
python -m scripts.run_empirical --data data/empirical --out results_empirical --quick

# 3. Figure 6 on its own (the slow six-panel fixed-d sweep; prints per-panel progress).
python -m scripts.run_figure6 --data data/empirical --out results_empirical
```

Flags: `--gamma` (baseline risk aversion, default 3), `--sensitivity-gammas`
(default `1.0 5.0`).

> **Invoke scripts with `python -m scripts.<name>` from the repo root.** The module
> form ensures the `subspace_mv` package is importable.

> **Data vintage.** The French library serves the current CRSP vintage (recorded in
> `data/empirical/provenance.json`), not the ~2010-era vintage Chen & Yuan used.
> Equal-weighted small-cap portfolios are revised across vintages, so some numbers
> differ from the paper; see `REPLICATION.md` §8.4 and §14. Figure 6 is slow
> (minutes), dominated by the N=100 panels sweeping `d` up to 60.

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
pip install -e .
```

## Tests

```bash
pytest -m "not slow"   # fast unit tests: formulas, data parsing, rolling correctness
pytest -m slow         # Monte Carlo regression tests (Section 3.1)
pytest                 # everything
```

Tests run offline. Section 3.1 uses `data/ff_calibration.json` (or a synthetic
stand-in). Section 3.2 data-integrity tests parse synthetic CSV fragments; the tests
that need the real dataset are skipped with a clear message unless
`data/empirical/processed/` has been populated by `scripts.download_data`.

## Layout

```
subspace_mv/
  factor_data.py            Section 3.1: French factor download, calibration
  simulate.py               Section 3.1: three-factor model, population moments
  portfolios.py             portfolio rules, Sharpe, corrected Bai-Ng criterion
  experiments.py            Section 3.1: Monte Carlo logic for Figures 2-5
  plots.py                  Section 3.1: matplotlib rendering
  empirical_data.py         Section 3.2: French portfolio/RF download, processing, provenance
  empirical_portfolios.py   Section 3.2: the seven rules, covariance conventions
  empirical_experiments.py  Section 3.2: rolling engine, Table 1, Figure 6, diagnostics
  empirical_plots.py        Section 3.2: Figure 6 and diagnostic rendering
scripts/
  calibrate.py              Section 3.1 calibration CLI
  run_experiments.py        Section 3.1 runner CLI
  download_data.py          Section 3.2 data download CLI
  run_empirical.py          Section 3.2 Table 1 + diagnostics runner CLI
  run_figure6.py            Section 3.2 Figure 6 runner CLI
tests/                      pytest unit + regression suite
data/
  ff_calibration.json       Section 3.1 cached calibration
  empirical/processed/      Section 3.2 processed decimal data (raw/ is gitignored)
  empirical/provenance.json source URLs, download date, vintage, checksums
RESULTS.md                  combined findings report for Sections 3.1 and 3.2
```
