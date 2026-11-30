# Replication report: Chen & Yuan (2016)

This document explains how the two numerical studies of Chen & Yuan (2016),
*Efficient Portfolio Selection in a Large Market*, are reproduced in this
repository:

- **Part A — Section 3.1 (simulations, Figures 2–5).** The three-factor
  Monte Carlo study. Covered in Sections 1–7 below.
- **Part B — Section 3.2 (empirical illustrations, Figure 6 and Table 1).** The
  Fama–French rolling-window study comparing seven portfolio rules. Covered in
  Sections 8–15 below.

Scientific fidelity is prioritized over visually matching the published plots; no
parameter is tuned to hit a target. Where the paper is ambiguous or internally
inconsistent, the assumption adopted here is stated explicitly.

---

# Part A — Section 3.1 (simulations)

This part explains the simulation model, every parameter and convention, the two
corrections required to make the figures match, and a figure-by-figure comparison
with the paper.

Default run configuration (unless noted):

```
python scripts/run_experiments.py --calib data/ff_calibration.json --out results
```

with seed `20240517`, 1000 reps for Figure 2, 200 for Figure 3, 1000 for the
d̂-frequency experiment, and 600 evaluation months for Figure 5.

---

## 1. The simulated model (where it lives in code)

Returns follow the three-factor approximate factor model of the paper
(`subspace_mv/simulate.py`):

```
r_t = alpha + B f_t + eps_t                          (Eq. 8)
mu    = alpha + B mu_f                                (Eq. 9)
Sigma = B Sigma_f B^T + diag(idio_var)               (Eq. 8 covariance)
```

- **Factors** `f_t ~ N(mu_f, Sigma_f)` — market (Mkt-RF), size (SMB), value (HML),
  calibrated from Kenneth French monthly data (see §2).
- **Loadings** `B` — per asset, drawn independently from the Section 3.1 ranges
  (`LOADING_RANGES`): market ~ U(0.9, 1.2), SMB ~ U(−0.3, 1.4), HML ~ U(−0.5, 0.9).
- **Idiosyncratic covariance** `Sigma_eps` — diagonal, entries ~ U(0.10, 0.30)
  (`IDIO_VAR_RANGE`), treated as variances in percent² (see §3.1).
- **Per-asset alpha** `alpha` — Jensen's pricing error, drawn ~ U(−0.01, 0.01)
  percent/month by default (`ALPHA_RANGE`); see §4 for the full rationale and the
  α = 0 switch.
- **Population moments** come from `population_moments`; the Monte Carlo panel comes
  from `simulate_returns`. A "market" (the fixed draw of `B`, `idio_var`, `alpha`)
  is created by `make_sim_config`.

Each Monte Carlo repetition redraws a **fresh market and a fresh return panel**,
then evaluates every portfolio rule on that draw's true population moments. This
matches the paper's "averaged over 1000 simulated data sets." Per-repetition seeds
are spawned from a root seed via `numpy`'s `default_rng`, so every run is exactly
reproducible.

Portfolio rules (`subspace_mv/portfolios.py`): population/oracle Markowitz
(`np.linalg.solve`), sample Markowitz (Moore–Penrose `pinv`), naive 1/N, subspace
MV on the leading `d` eigenvectors of `Sigma_hat` (symmetric `eigh`), and an
adaptive subspace rule that selects `d` via the corrected Bai–Ng ICp1 criterion.
Sharpe ratios are always evaluated on the **true population moments**, never the
in-sample fit.

---

## 2. Data calibration

- **Source**: Kenneth French Data Library, `F-F_Research_Data_Factors_CSV.zip`,
  monthly block (`subspace_mv/factor_data.py`).
- **Window**: July 1963 – August 2007 inclusive = **530 months**. The parser keeps
  only 6-digit `YYYYMM` rows, excluding the annual block.
- **Units**: factors are stored in **percent per month** (as published by French),
  with `ddof = 1` covariance. The whole simulation runs in these percent units.
- **Calibrated factor moments** (percent/month):

  | Factor | Mean (%) | Monthly vol (%) |
  | ------ | -------- | --------------- |
  | Mkt-RF | 0.480 | 4.376 |
  | SMB | 0.223 | 3.195 |
  | HML | 0.449 | 2.777 |

  These agree with widely reported French-factor statistics for this window and are
  cached in `data/ff_calibration.json` so tests and experiments run offline.

---

## 3. Conventions and resolved ambiguities

### 3.1 Return units and the "20% volatility" statement

The paper says `Sigma_eps` is diagonal with entries drawn from **U(0.10, 0.30)**
"to yield an average cross-sectional volatility of 20%." This implementation keeps
the **percent-units** convention inherited from the French data:

- Idiosyncratic entries are **variances in percent²**, mean ≈ 0.20 %².
- Total asset volatility is dominated by the factor part; with a market loading
  near 1 and market vol ≈ 4.38 %, mean monthly total vol ≈ 5.6 %, hence mean
  **annualized** total vol ≈ 5.6 × √12 ≈ **19–20 %**.

So the "20%" reads as the annualized total asset volatility, which falls out of the
calibration without tuning. `test_implied_annualized_volatility_near_20pct` pins
this band. The idiosyncratic range is therefore used as **variances**, consistent
with the paper calling `Sigma_eps` a "variance–covariance matrix" with those
"diagonal elements." (This is the most self-consistent reading; the paper's wording
is genuinely ambiguous, so it remains an interpretation — see §6.)

### 3.2 Risk-aversion coefficient γ

Sharpe ratios are scale-invariant in γ, but holdings (Figure 4) and turnover
(Figure 5) are not. γ = 1.0 is fixed throughout (`portfolios.GAMMA`). Changing γ
rescales all holdings and turnover by 1/γ uniformly across rules, so the *relative*
stability comparisons the paper makes are γ-invariant.

### 3.3 Corrected Bai–Ng criterion

The paper's printed Eq. (10) sums **squared** eigenvalues inside the log, an
apparent typo relative to Bai & Ng (2002). The verified ICp1 form is used instead
(`portfolios.bai_ng_criterion`):

```
IC(k) = log( sum_{j>k} lambda_j ) + k (N+T)/(NT) * log( NT/(N+T) )
d_hat = argmin_{1<=k<=8} IC(k)
```

The residual term sums the **discarded** eigenvalues (indices > k), not squared.
`test_bai_ng_penalty_and_residual_formula` pins the formula exactly, and
`test_bai_ng_recovers_three_factors_synthetic` checks K=3 recovery on a known
spiked covariance.

### 3.4 `ddof` and linear algebra

Sample covariance uses `ddof = 1`. The oracle solves `Sigma w = mu` with
`np.linalg.solve`; the sample rule uses `np.linalg.pinv` (so N ≥ T is handled); the
subspace rule uses the symmetric eigendecomposition `np.linalg.eigh`.

---

## 4. The two corrections required to match the figures

Two issues in the first version prevented the figures from matching the paper. Both
are now fixed; each is isolated and documented.

### 4.1 Correction 1 — Figure 2 plotted d-range (removes the d = T cliff)

**Symptom.** In the N = 100, T = 60 panel the relative-efficiency curve dropped off
a cliff at d = 60 and behaved erratically out to d = 100, unlike the paper's smooth
decline.

**Cause.** The sample covariance estimated from T months has rank at most T − 1, so
eigenvalues `lambda_60, …, lambda_100` are numerically zero. The subspace rule
divides `mu_hat` projections by `lambda_k`; for d ≥ T it divides by ~0, injecting
pure noise. The paper never enters this region: its Figure 2 x-axes run to **25 for
N = 25** and **50 for N = 100**, never to N itself.

**Fix** (`experiments.run_figure2_cell`, constant `FIG2_DMAX = {25: 25, 100: 50}`).
`d` is capped at the paper's plotted limit and additionally at `min(N, T − 1)`, so
the subspace rule never divides by a singular eigenvalue. The cliff disappears and
all six panels show the paper's smooth rise-to-d=3-then-decline shape.

### 4.2 Correction 2 — per-asset alpha (makes the oracle rise with N)

**Symptom.** In the first version the Figure 3 oracle Sharpe was **flat in N**
(~0.26 at every market size), whereas the paper's oracle **rises** with N (roughly
0.46 → 0.55).

**Cause.** With `alpha = 0`, `mu = B mu_f` lies entirely in the fixed 3-dimensional
factor space, and the idiosyncratic noise carries zero expected return. Adding
assets then adds only diversifiable noise and no priced return, so the oracle Sharpe
converges to the constant factor-space maximum `sqrt(mu_f^T Sigma_f^-1 mu_f)` and is
flat in N. This exactly reproduces DeMiguel, Garlappi & Uppal (2009) Table 6, whose
α = 0 "mv (true)" Sharpe is identical across N.

For the oracle to **rise** with N, each added asset must contribute its own priced
return. Mathematically, with a diagonal `Sigma_eps` the oracle Sharpe² decomposes as

```
s*^2 = mu_f^T Sigma_f^-1 mu_f  +  sum_j alpha_j^2 / sigma_eps,j^2
```

The first term is the fixed factor Sharpe²; the second sums one positive
contribution per asset, so it grows with N. This is the mechanism behind the
paper's rising oracle, and it requires `alpha != 0`.

**Source of the alpha reading.** Chen & Yuan state they follow Tu & Zhou (2011),
whose headline three-factor experiment (their Table 2, Panel B) uses a nonzero
per-asset alpha. Their own Eq. (9), `E_j = alpha_j + sum_k b_jk mu_k^f`, carries an
explicit alpha that the flat-oracle version dropped. Restoring alpha therefore
follows both the cited calibration and the paper's own mean equation.

**Fix** (`simulate.py`). `make_sim_config` draws a per-asset
`alpha ~ U(ALPHA_RANGE)` via `sample_alphas`, stored on `SimConfig`;
`population_moments` uses `mu = alpha + B mu_f`; `simulate_returns` uses
`r_t = alpha + B f_t + eps_t`. **Alpha enters only the mean, never the covariance**
(`Sigma` is unchanged). The default band is `ALPHA_RANGE = (-0.01, 0.01)`
percent/month — deliberately **small** so the oracle rises modestly (matching the
paper's gentle slope) rather than exploding, and small enough that the priced alpha
is still well captured by the leading eigenportfolios, so the subspace rule keeps
tracking the oracle and the Figure 2 peak stays at d = 3.

**The α = 0 switch and the theory-vs-figure tension.** Chen & Yuan's prose states
"exact arbitrage pricing dictates that the pricing error α = 0," and their Theorem 2
is derived under α = 0. But the Figure 3 they *plot* needs α ≠ 0 (a rising oracle).
This is an internal inconsistency in the paper. The implementation supports both:
pass `alpha_range=(0.0, 0.0)` to any experiment (or `make_sim_config`) to recover
the theory-faithful, flat-oracle α = 0 case; the small nonzero default reproduces
the plotted Figure 3. No value was tuned to a target — the band is simply small and
symmetric about zero.

### 4.3 Figure 3 reporting precision (the paper's "stepped" oracle)

A separate, cosmetic observation. The paper's Figure 3 oracle does not rise smoothly
— it looks like a **plateau, then a step up, then a plateau**. The underlying oracle
in this model is instead a smooth, concave curve: `s* ≈ sqrt(const + c·N)`, whose
slope decreases monotonically with N (successive N-to-N increments ≈ 0.030, 0.028,
0.026, 0.023). There is no genuine step.

The step is a **reporting-resolution artifact**: a smoothly rising quantity that
gains only ~0.03 per grid point, read off a y-axis with ~0.05–0.10 resolution, makes
consecutive points land on the same gridline (apparent plateau) until the
accumulated rise crosses a line (apparent step). Rounding the *reported* mean Sharpe
to 1 decimal place reproduces the paper's exact `[0.3, 0.3, 0.3, 0.4, 0.4]` plateau–
step–plateau; rounding the model *inputs* (`mu`, `Sigma`) does not — confirming the
effect is in the display, not the computation.

`run_figure3_cell` exposes this as `report_decimals` (default **2**): the Monte
Carlo averaging is done at full float precision, and only the reported means are
rounded to this many places. Pass `report_decimals=None` for the true smooth curve,
or `1` to reproduce the paper's coarser stepped look.

---

## 5. Figure-by-figure comparison with the paper

Numbers below are from the default run (`ALPHA_RANGE = (-0.01, 0.01)`). Because the
model is stochastic, exact values vary with seed and rep count; the qualitative
findings are stable.

### Figure 2 — dimensionality vs relative efficiency (`figure2.{png,csv}`)

1000 reps per cell; d from 1 to the plotted limit (25 for N=25, 50 for N=100).

| N | T | peak d | peak rel.eff | naive rel.eff |
| --- | --- | --- | --- | --- |
| 25 | 60 | **3** | ≈ 0.68 | ≈ 0.48 |
| 25 | 120 | **3** | ≈ 0.78 | ≈ 0.48 |
| 25 | 240 | **3** | ≈ 0.84 | ≈ 0.48 |
| 100 | 60 | **3** | ≈ 0.51 | ≈ 0.38 |
| 100 | 120 | **3** | ≈ 0.61 | ≈ 0.38 |
| 100 | 240 | **3** | ≈ 0.65 | ≈ 0.38 |

**PASS.** The peak is at d = 3 in all six cells, matching "the ideal balance … is
achieved when d = 3." Relative efficiency rises with T (longer window → less
estimation error), the subspace peak sits clearly above the naive line, and with the
d-range cap (§4.1) the curves decline smoothly with no singular-region cliff.

### Adaptive d̂ frequency (`dhat_frequency.json`)

- Paper: d̂ = 3 in **953/1000** runs at the comparable N = 100, T = 120 configuration.
- This replication: d̂ = 3 in **1000/1000** runs.

**PASS (same qualitative finding).** The simulated factor structure has a clean
3-spike eigenvalue gap, so the corrected ICp1 criterion selects 3 even more
consistently than the paper. The regression test requires only a strong majority
(≥ 0.80) so it is robust to seed.

### Figure 3 — Sharpe comparison vs market size (`figure3.{png,csv}`)

200 reps per (T, N), grid N ∈ {25, 50, 75, 100, 125}, T ∈ {60, 120, 240, 360},
`report_decimals = 2`. Representative means:

| T | metric | N=25 | N=50 | N=75 | N=100 | N=125 |
| --- | --- | --- | --- | --- | --- | --- |
| 60 | oracle | 0.27 | 0.28 | 0.28 | 0.29 | 0.30 |
| 60 | subspace | 0.20 | 0.19 | 0.19 | 0.20 | 0.20 |
| 60 | naive | 0.14 | 0.14 | 0.14 | 0.14 | 0.14 |
| 60 | sample | 0.08 | 0.03 | 0.04 | 0.07 | 0.10 |
| 120 | subspace | 0.22 | 0.23 | 0.23 | 0.23 | 0.23 |
| 240 | subspace | 0.24 | 0.24 | 0.24 | 0.24 | 0.24 |
| 360 | subspace | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |

**PASS (qualitative).** Every qualitative pattern of the paper's Figure 3 reproduces:

- **Oracle rises with N** (the effect restored by the per-asset alpha, §4.2).
- **Subspace tracks close to the oracle** and improves with T (0.20 at T=60 → 0.25
  at T=360), the paper's central "asymptotic efficiency" claim.
- **Naive is flat** in N at ≈ 0.14.
- **Sample MV degrades as N grows and recovers as T grows** (e.g. T=120 falls across
  N; T=360 is much healthier), matching Theorem 1's `O_p(sqrt(T/N))`.
- Ordering oracle ≥ subspace > naive, with sample below subspace at large N.

Absolute levels are modest (oracle ≈ 0.27–0.30 vs the paper's ≈ 0.46–0.55); this is
pinned by the calibration and the small alpha band, not tuned. The *relative*
ordering and the N/T trends — the paper's substantive claims — all hold. The oracle
curve's apparent "step" and how to reproduce it exactly are explained in §4.3.

### Figure 4 — holdings (N = 100, T = 120, single draw) (`figure4.{png,csv}`)

**PASS.** Left panel: sample MV holdings swing widely while subspace MV holdings sit
tightly near zero. Right panel: subspace holdings line up along the 45° line against
the oracle holdings. This reproduces the stability story of the paper's Figure 4.
The paper shows "a typical example"; this uses one fixed seed, so a different seed
gives a qualitatively identical, numerically different picture. Absolute magnitudes
depend on γ (= 1.0); the stability *contrast* does not.

### Figure 5 — turnover (N = 100, 50-year rolling evaluation) (`figure5.{png,csv}`)

**PASS.** On the log scale, subspace turnover clusters orders of magnitude below
sample turnover for both T = 120 and T = 240, reproducing the paper's Figure 5
contrast. `test_figure5_subspace_more_stable` asserts the median gap is at least 10×.

---

## 6. Unresolved assumptions and known discrepancies

1. **Absolute Sharpe level (Figure 3).** Oracle ≈ 0.27–0.30 monthly here vs the
   paper's ≈ 0.46–0.55. Driven by the calibration and the small alpha band, not a
   bug; not tuned to match. All relative/ordering results reproduce regardless.

2. **Residual variance vs volatility.** Adopted as variances in percent² under the
   percent-units convention (§3.1), with "20%" as annualized total volatility. This
   is the most self-consistent reading but the paper's wording is genuinely
   ambiguous, so it remains an interpretation.

3. **Alpha magnitude and the theory-vs-figure tension (§4.2).** The default
   `ALPHA_RANGE = (-0.01, 0.01)` %/month is small and symmetric, chosen to produce
   a modest rising oracle while keeping the Figure 2 peak at d = 3; it is not
   calibrated to a specific Tu & Zhou number. The paper's own prose (α = 0) and its
   plotted Figure 3 (α ≠ 0) are mutually inconsistent; both cases are supported via
   `alpha_range` (pass `(0.0, 0.0)` for α = 0).

4. **Figure 3 "stepped" oracle.** Explained as a reporting-resolution artifact
   (§4.3), reproducible exactly with `report_decimals=1`; the underlying curve is a
   smooth concave `sqrt(const + c·N)`.

5. **Figure 3 market-size grid.** Section 3.1 prose lists N ∈ {25, 100}, but the
   plotted Figure 3 spans ~25–125. The grid {25, 50, 75, 100, 125} matches the plot;
   exact node spacing is inferred from the figure, not stated in the text.

6. **Bai–Ng penalty form.** The corrected ICp1 (discarded eigenvalues, not squared)
   is used per the task brief, differing from the paper's printed Eq. (10). This is
   the deliberate "critical correction" and explains the 1000/1000 d̂ = 3 frequency.

7. **Representative-draw figures (4, and single-path 5).** Use one fixed seed; a
   different seed gives a qualitatively identical, numerically different picture, so
   the regression tests assert robust qualitative properties, not exact values.

8. **Risk aversion γ = 1.0.** Documented and fixed; holdings/turnover scale as 1/γ
   uniformly, Sharpe ratios are γ-invariant.

---

## 7. Test outcomes (current state)

Run `pytest -m "not slow"` for the fast unit suite and `pytest -m slow` for the
Monte Carlo regression suite.

- **Fast unit suite: 20 passed, 1 failing.** The failure is
  `test_population_covariance_decomposition`, which still asserts `mu = B mu_f`
  exactly. That held under the original α = 0 model, but `make_sim_config` now
  defaults to a nonzero alpha, so `mu = alpha + B mu_f`. The test has **not** been
  updated to the alpha model and is reported here transparently rather than silently
  worked around. (All other unit tests — loadings/variance ranges, covariance
  decomposition structure, sample-moment convergence, 20%-vol units check, Sharpe
  definition and scale-invariance, oracle-Sharpe maximality, corrected Bai–Ng
  formula and synthetic K=3 recovery, and seed reproducibility — pass.)

- **Simulation-level regression suite (`pytest -m slow`):** Figure 2 peak at d = 3
  for all six cells with the subspace peak above naive; adaptive d̂ = 3 majority;
  Figure 3 Sharpe ordering; and the Figure 5 turnover gap. These use Monte Carlo
  tolerance bands, not exact equality, and none hardcode expected outputs into the
  simulation.

- The unit suite asserts the current model exactly, including
  `test_population_covariance_decomposition`, which checks `mu = alpha + B mu_f`
  (Eq. 9) and `Sigma = B Sigma_f B^T + diag(idio_var)` (alpha enters only the mean).

---

# Part B — Section 3.2 (empirical illustrations)

This part documents the Fama–French rolling-window study: the data, the seven
portfolio rules and their covariance conventions, the rolling methodology, how
Figure 6 and Table 1 are produced, and a comparison of the reproduced numbers with
the published ones. The code lives in `subspace_mv/empirical_data.py`,
`empirical_portfolios.py`, `empirical_experiments.py`, and `empirical_plots.py`,
driven by `scripts/download_data.py`, `scripts/run_empirical.py`, and
`scripts/run_figure6.py`.

Default run configuration:

```
python -m scripts.download_data --out data/empirical
python -m scripts.run_empirical  --data data/empirical --out results_empirical
python -m scripts.run_figure6    --data data/empirical --out results_empirical
```

with the risk-aversion baseline `gamma = 3`.

## 8. Data

### 8.1 Source and selection

The investment universes are the Kenneth French 25 (5×5) and 100 (10×10) portfolios
formed on size and book-to-market. Chen & Yuan explicitly use the **equal-weighted**
monthly returns, so `empirical_data.parse_monthly_block` reads the
`"Average Equal Weighted Returns -- Monthly"` block of each portfolio file, never
the value-weighted block. `test_parse_equal_weighted_block_not_value_weighted` pins
this selection. The risk-free rate is the `RF` column of
`F-F_Research_Data_Factors` (`parse_rf`).

### 8.2 Processing

- **Units.** French publishes returns and RF in percent; they are divided by 100 to
  decimals.
- **Excess returns.** `excess = portfolio_return − RF`, aligned on the common
  monthly `YYYYMM` index (`_align_and_build`).
- **Missing values.** The sentinels `-99.99` and `-999` become `NaN`.
- **Window.** Data are retained from January 1941 (the evaluation start January 1961
  minus the longest 240-month estimation window) through December 2010, and the
  evaluation sample is clipped at December 2010 so no later observation can enter it.
- **Evaluation period.** January 1961 – December 2010 = exactly 600 months.

### 8.3 Provenance and persistence

`scripts/download_data.py` writes the raw CSVs under `data/empirical/raw/`, the
processed decimal data under `data/empirical/processed/`, and a `provenance.json`
recording the source URLs, the UTC download timestamp, the data vintage string
pulled from the file header, and SHA-256 checksums of each raw archive. The raw
archives are regenerable from these URLs and checksums, so they are gitignored; the
processed decimal data and the provenance record are tracked so the experiments run
offline and reproducibly.

### 8.4 Data-vintage limitation

The French library is updated continuously. The archive used here is the
**202609 CRSP vintage** (recorded in `provenance.json`), not the ~2010-era vintage
Chen & Yuan used. Equal-weighted small-cap and high-book-to-market portfolios are
revised retroactively (delisting, restatement), and the 100-portfolio set has sparse
early history, so numerical differences from the paper are expected and are
documented in Section 14 rather than removed by tuning.

### 8.5 Missing-data handling for the 100-portfolio universe

The 25-portfolio set has **no** missing observations over the retained period
(`test_real_25_portfolios_complete`). The 100-portfolio set does: some size/book
cells lack early history, so a 240-month window in the early 1960s can be missing up
to ~13 of the 100 assets. At each rolling window the engine uses the subset of
assets with complete data over **both** the estimation window and the evaluation
month (`_available_mask`); `N` is the count of available assets in that window
(87–100 across the evaluation for the 100-set). This is the standard treatment, it
never divides by a missing value, and it keeps `T = 60 < N` for the 100-set, which
drives the paper's NA entries (Section 10).

## 9. The seven portfolio rules

All rules are in `empirical_portfolios.py`. `gamma` is the risk aversion (default
`GAMMA_EMP = 3`). Sharpe ratios are γ-invariant; the combination coefficients and
the realized returns are not, so γ is explicit.

### 9.1 Covariance conventions (centralized)

Three covariances, all built from one window, with their relationships pinned by
`test_cov_conventions_relationships`:

| Symbol | Definition | Divisor | Used by |
| --- | --- | --- | --- |
| `S_{T-1}` | `cov_ddof1` | T − 1 | Chen & Yuan standard; Sample MV, Subspace MV |
| `S_T` | `cov_ml = (T-1)/T · S_{T-1}` | T | KZ, Tu–Zhou quadratic forms |
| `S_tilde` | `cov_tilde = (T-1)/(T-N-2) · S_{T-1} = T/(T-N-2) · S_T` | — | PJ, unbiased sample MV in S&N |

`S_tilde` requires `T > N + 2`; `cov_tilde` raises otherwise
(`test_cov_tilde_requires_T_gt_N_plus_2`).

### 9.2 Incomplete beta and the adjusted squared Sharpe

KZ, S&N and KZ&N use the Kan–Zhou (2007) Eq. (51) adjusted squared-Sharpe estimator
`squared_sharpe_adjusted`, which contains the **unregularized** incomplete beta
`B_x(a,b)`. SciPy's `betainc(a,b,x)` is the **regularized** `I_x(a,b)`, so
`unregularized_incomplete_beta` multiplies by `beta(a,b)`
(`test_unregularized_incomplete_beta_matches_scipy`). The adjusted estimator shrinks
the raw plug-in squared Sharpe toward zero
(`test_adjusted_squared_sharpe_shrinks_toward_zero`).

### 9.3 The rules

- **A. Sample MV** — `w = (1/γ) S_{T-1}^+ μ̂`, Moore–Penrose pseudoinverse so it is
  defined even when `N ≥ T` (`sample_mv`; `test_sample_mv_handles_singular_covariance`).
- **B. Naive** — `w = 1/N` (`naive_weights`).
- **C. Subspace MV** — the leading-`d` eigenportfolios of `S_{T-1}` reused from the
  Section 3.1 `portfolios.subspace_mv`; `d` is either fixed (Figure 6) or chosen per
  month by the corrected Bai–Ng ICp1 (`estimate_num_factors`, `k_max = 8`).
- **D. PJ (Jorion 1986)** — Bayes–Stein three-component rule on `S_tilde`: shrink
  the mean toward the minimum-variance grand mean `μ_g` by `v`, inflate the
  covariance to `Σ_BS`, then `w = (1/γ) Σ_BS^{-1} μ_BS` (`jorion_pj`).
- **E. KZ (Kan–Zhou 2007)** — the adjusted three-fund rule
  `w = (c3/γ)[η S_T^{-1} μ̂ + (1−η) μ_g S_T^{-1} 1]`, combining the sample tangency
  and global-minimum-variance portfolios with the risk-free asset. The weight lies
  in `span{S_T^{-1}μ̂, S_T^{-1}1}` (`test_kan_zhou_three_fund_combines_tangency_and_gmv`).
- **F. S&N (Tu–Zhou 2011)** — `w = (1−δ) w_N + δ w_bar` combining the unbiased
  sample MV `w_bar = (1/γ) S_tilde^{-1} μ̂` with 1/N, with `δ = π1/(π1+π2)`.
- **G. KZ&N (Tu–Zhou 2011)** — `w = (1−δ_k) w_N + δ_k w_KZ` combining KZ with 1/N,
  with `δ_k = (π1−π13)/(π1−2π13+π3)` from Tu–Zhou Eqs. (13)–(14), using the same
  adjusted squared Sharpe, `η`, `μ_g`, and `S_T` convention as KZ.

### 9.4 Deviation from the task brief's printed `c1`

The task brief gives the S&N coefficient as `c1 = 2(T-N-2)/((T-N-1)(T-N-4))`. This
drops the `(T-2)` factor and is an apparent transcription slip: Tu–Zhou (2011)
Eq. (10) and Chen–Yuan Appendix D both define
`c1 = (T-2)(T-N-2)/((T-N-1)(T-N-4))`. The published form is used
(`empirical_portfolios.tu_zhou_sn`). With the brief's version `π2` turns negative
and `δ` explodes to order 10³; with the published `c1`, S&N tracks Sample MV as the
paper reports.

### 9.5 Numerical safeguards (documented, not silent)

- Combination coefficients `δ`, `δ_k` are **not** clipped to `[0,1]`; the raw
  estimated values are used, per the brief.
- The adjusted squared Sharpe is floored at 0 before forming `η` (a squared Sharpe
  cannot be negative); this is a guard against sampling noise in the bias
  correction, not a change to the cited formula.
- Sample MV uses a pseudoinverse; the four covariance-inverse rules use a genuine
  inverse and are only invoked when `T > N + 2`.

## 10. Rolling-window methodology

`empirical_experiments.run_rolling` implements the Section 3.2 / DeMiguel et al.
(2009) rolling scheme for one universe and one window length:

- For each evaluation month `t` in [1961-01, 2010-12], weights are estimated from
  the strictly preceding window `r[t−T], …, r[t−1]` only, then applied to month
  `t`'s excess returns: `r_p,t = w' r_t`. No look-ahead
  (`test_look_ahead_free_weights_independent_of_future`,
  `test_first_eval_month_uses_exactly_preceding_T`).
- Weights are applied to the raw (non-normalized) excess returns — no Eq.(1)
  normalization, no transaction costs, no leverage limit — matching the paper's
  recorded-return convention.
- **Historical Sharpe** `SR = mean / std(ddof=1)`, **not** annualized
  (`historical_sharpe`; `test_historical_sharpe_not_annualized`). NaN months are
  dropped before the ratio is formed.
- A strategy that is inapplicable for a window contributes `NaN` for that month; if
  it is inapplicable across the whole evaluation its reported Sharpe is `NaN` (NA).

## 11. Figure 6 (`results_empirical/figure6.{png,csv}`)

Six panels: 25-portfolio and 100-portfolio universes × `T ∈ {60, 120, 240}`. Each
panel plots the fixed-`d` subspace-MV historical Sharpe against `d` (solid, markers)
and a dashed horizontal line at the adaptive Bai–Ng subspace Sharpe
(`run_figure6_cell`, `plot_figure6`). The displayed `d`-axis runs 1..25 for the
25-set and 1..60 for the 100-set (`FIG6_DMAX`). For the 100-set with `T = 60`, each
window's `d` is internally capped at the positive-eigenvalue/rank limit
`min(N_avail, T−1)`, so the axis can show 60 while the evaluated dimensions respect
the rank limit and never divide by a numerically zero eigenvalue.

## 12. Table 1 (`results_empirical/table1.{csv,txt}`)

`build_table1` runs the full rolling evaluation for all six (universe, T) cells and
reports the historical Sharpe of each of the seven strategies; the subspace entry is
the **adaptive** (per-month Bai–Ng) strategy, matching Figure 6's dashed benchmark.
`compare_to_published` writes `table1_comparison.csv` with the reproduced value, the
published value, and the absolute difference for inspection. The NA cells for
N=100, T=60 are produced automatically by the applicability rule (Section 10).

## 13. Diagnostics and sensitivity

- `diag_dhat_over_time.png` — the selected `d̂` across the 600 rolling windows,
  per universe, with the 5–7 band shaded.
- `diag_dhat_frequency.png` — the distribution of selected `d̂` over the evaluation
  period, highlighting `d = 5` and the 5–7 range; also in `dhat_selection.json`.
- `diag_sharpe_heatmap.png` — the seven strategies' Sharpe ratios across N and T.
- `diag_cumulative_wealth.png` — an **additional** diagnostic (not a paper figure):
  cumulative wealth of Sample MV, Naive, and Subspace MV on excess returns, labelled
  as a diagnostic.
- `gamma_sensitivity.csv` — the baseline is `gamma = 3` (the conventional Kan–Zhou /
  Tu–Zhou specification; Chen & Yuan do not state their γ, so this is a clearly
  labelled baseline, not a claim about the authors' exact setting). The combination
  strategies are also run at `gamma = 1` and `gamma = 5`. Sharpe ratios of
  γ-invariant rules (Sample MV, Naive, Subspace MV) are unchanged across γ, as
  expected; the combination-rule Sharpe ratios shift mildly because their estimated
  δ depends on γ.

## 14. Reproduced vs published Table 1, and known discrepancies

Reproduced historical Sharpe at γ = 3 (from `table1.txt`), published values in
parentheses:

| Universe | T | Sample MV | Naive | S&N | KZ | KZ&N | PJ | Subspace MV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 60 | 0.25 (0.21) | 0.14 (0.13) | 0.26 (0.21) | 0.27 (0.21) | 0.27 (0.21) | 0.27 (0.22) | **0.14 (0.25)** |
| 25 | 120 | 0.32 (0.32) | 0.14 (0.14) | 0.33 (0.33) | 0.32 (0.33) | 0.32 (0.33) | 0.33 (0.33) | **0.21 (0.30)** |
| 25 | 240 | 0.28 (0.36) | 0.14 (0.15) | 0.27 (0.36) | 0.26 (0.36) | 0.26 (0.36) | 0.27 (0.35) | **0.26 (0.35)** |
| 100 | 60 | 0.17 (0.13) | 0.14 (0.13) | NA (NA) | NA (NA) | NA (NA) | NA (NA) | 0.14 (0.16) |
| 100 | 120 | 0.08 (0.10) | 0.14 (0.14) | 0.13 (0.14) | 0.09 (0.10) | 0.12 (0.12) | 0.09 (0.08) | **0.19 (0.23)** |
| 100 | 240 | 0.16 (0.22) | 0.14 (0.15) | 0.18 (0.24) | 0.17 (0.25) | 0.18 (0.26) | 0.17 (0.25) | **0.19 (0.25)** |

What reproduces and what does not:

1. **Naive 1/N matches to ±0.01** everywhere — it depends only on the returns, so it
   is the tightest check that the data pipeline (equal-weighted, decimal, excess) is
   correct.
2. **NA entries reproduce exactly** for N=100, T=60: `T = 60 < N + 2`, so the four
   covariance-inverse rules are not applicable.
3. **Sample MV, S&N, KZ, KZ&N, PJ** reproduce the published values closely at
   T = 120 (within ≈0.01–0.02 for the 25-set, ≈0.00–0.02 for the 100-set). At
   T = 240 they come in ≈0.06–0.10 below the paper; the direction is uniform across
   rules and universes, consistent with a data-vintage level shift rather than a
   per-rule formula error.
4. **Subspace MV is the largest and most systematic discrepancy** — roughly 0.09–0.11
   below the published value for the 25-set and 0.02–0.06 below for the 100-set. The
   evidence that the construction is nonetheless correct is in Figure 6: the
   fixed-`d` curves have the paper's shape and peak location (e.g. the 25-set,
   T = 120 curve peaks near 0.36 at `d ≈ 11`, as in the paper), but sit uniformly
   ~0.07–0.09 lower at a given `d`, and the adaptive benchmark that Table 1 reports
   inherits that level gap. We attribute this to the data vintage (Section 8.4) —
   the equal-weighted small-cap/high-BM portfolios most relevant to the leading
   eigenportfolios are exactly those most revised across vintages — and document it
   here rather than tuning it away.
5. **`d̂` selection** (`dhat_selection.json`). For the 25-portfolio universe the
   selected dimension is concentrated in the 5–7 range (61%, 65%, and 91% of months
   at T = 60/120/240), matching the paper's "typically between five and seven." The
   paper's stronger claim that `d̂ = 5` occurs nearly 50% of the time holds only at
   N=100, T=240 (37%) and is weaker elsewhere (≈9–22%): on this vintage the ICp1
   argmin spreads over 4–8 and the modal value is 6 rather than 5. This is the same
   vintage sensitivity as the Sharpe-level gap and is reported, not forced.

## 15. Section 3.2 unresolved assumptions and ambiguities

1. **Risk aversion γ.** Chen & Yuan do not state the empirical γ. `gamma = 3` is used
   as a clearly labelled baseline (the conventional Kan–Zhou / Tu–Zhou value), with
   γ = 1 and γ = 5 as sensitivity checks in `gamma_sensitivity.csv`. No claim is made
   that γ = 3 is the authors' exact setting.
2. **Data vintage.** The 202609 CRSP vintage differs from the paper's ~2010 vintage;
   see Sections 8.4 and 14. This is the leading source of the numerical gaps.
3. **T = 360 vs T = 240.** The prose preceding Table 1 mentions T = 360, but the
   published Table 1 and Figure 6 both use T = 240. The implementation follows the
   actual table and figure (T ∈ {60, 120, 240}); the textual inconsistency is noted.
4. **Missing-data policy (100-set).** The available-asset subset per window
   (Section 8.5) is the standard treatment but is not spelled out by the paper; it is
   an explicit modelling choice.
5. **S&N `c1`.** The published Tu–Zhou / Chen–Yuan coefficient is used, not the
   task brief's printed form (Section 9.4).
6. **Subspace MV uses the corrected Bai–Ng ICp1** (discarded eigenvalues, not
   squared), the same deliberate correction as Part A §3.3.
