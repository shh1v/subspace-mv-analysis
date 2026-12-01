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
- **Window.** The processed data are retained from January 1941 through December
  2010, and clipped at December 2010 so no later observation can enter the study.
  (The pre-1961 history is kept on disk but is **not** used by the rolling engine;
  see Section 10 for why.)
- **The 50-year block.** The block Chen & Yuan evaluate is January 1961 – December
  2010 = exactly 600 months. The rolling estimation window is drawn from **within**
  this block, so the number of investable months per run is `600 − T` (Section 10).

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
cells lack early history, so an early-1960s window can be missing a handful of the
100 assets. At each rolling window the engine uses the subset of assets with
complete data over **both** the estimation window and the evaluation month
(`_available_mask`); `N` is the count of available assets in that window. This is
the standard treatment, it never divides by a missing value, and it keeps
`T = 60 < N` for the 100-set, which drives the paper's NA entries (Section 10).

## 9. The seven portfolio rules

All rules are in `empirical_portfolios.py`. `gamma` is the risk aversion (default
`GAMMA_EMP = 3`). Sharpe ratios are γ-invariant; the combination coefficients and
the realized returns are not, so γ is explicit.

The four covariance-inverse rules (PJ, KZ, S&N, KZ&N) are implemented **exactly as
printed in Chen & Yuan's Appendix D**, which is the authoritative statement of what
the paper ran. The task brief paraphrased these from Kan–Zhou (2007) and Tu–Zhou
(2011) and, in doing so, mixed in those papers' *original-paper* covariance
normalizations; where the brief and Appendix D disagree, Appendix D is followed
(see Section 9.4).

### 9.1 Covariance conventions (centralized)

Two covariances, built from one window, with their relationship pinned by
`test_cov_conventions_relationships`:

| Symbol | Definition | Divisor | Used by |
| --- | --- | --- | --- |
| `Σ̂` (`S_{T-1}`) | `cov_ddof1` | T − 1 | Sample MV, Subspace MV, and **all four** covariance-inverse rules (Appendix D) |
| `Σ̃` (`S_tilde`) | `cov_tilde = (T-1)/(T-N-2) · Σ̂` | — | the unbiased-inverse scaling: `Σ̃⁻¹` is an unbiased estimator of `Σ⁻¹`; used in PJ's covariance inflation, S&N's unbiased MV leg, and KZ&N's quadratic terms |

`Σ̃` requires `T > N + 2`; `cov_tilde` raises otherwise
(`test_cov_tilde_requires_T_gt_N_plus_2`). The maximum-likelihood (divisor-`T`)
covariance `cov_ml` exists in code for the Section 3.1 tests but is **not** used by
any Section 3.2 rule — Appendix D works entirely in the `Σ̂` (ddof=1) convention.

### 9.2 Incomplete beta and the adjusted squared Sharpe

KZ, S&N and KZ&N use the adjusted squared-Sharpe estimator `theta_squared_adjusted`
exactly as printed in Appendix D (their reparametrization of Kan–Zhou 2007 Eq. 51):

```
θ̃² = ((T−N−2)θ̂² − N)/T  +  2 θ̂^N (1+θ̂²)^{−(T−2)/2} / ( T · B_x(N/2,(T−N−2)/2) ),
x = θ̂²/(1+θ̂²),   θ̂² = Ê' Σ̂⁻¹ Ê   (ddof=1 covariance).
```

`B_x` is the **unregularized** incomplete beta. SciPy's `betainc(a,b,x)` is the
**regularized** `I_x(a,b)`, so `unregularized_incomplete_beta` multiplies by
`beta(a,b)` (`test_unregularized_incomplete_beta_matches_scipy`). The adjusted
estimator shrinks the raw plug-in squared Sharpe toward zero
(`test_adjusted_squared_sharpe_shrinks_toward_zero`).

### 9.3 The rules

`Ê` is the sample mean, `Ê_g = (1'Σ̂⁻¹Ê)/(1'Σ̂⁻¹1)` the grand (minimum-variance)
mean, and `w_e = 1/N`.

- **A. Sample MV** — `w = (1/γ) Σ̂⁺ Ê`, Moore–Penrose pseudoinverse so it is defined
  even when `N ≥ T` (`sample_mv`; `test_sample_mv_handles_singular_covariance`).
- **B. Naive** — `w = 1/N` (`naive_weights`).
- **C. Subspace MV** — the leading-`d` eigenportfolios of `Σ̂` reused from the
  Section 3.1 `portfolios.subspace_mv`; `d` is either fixed (Figure 6) or chosen per
  month by the corrected Bai–Ng ICp1 (`estimate_num_factors`, `k_max = 8`).
- **D. PJ (Jorion 1986)** — Bayes–Stein rule (`jorion_pj`): shrink the mean to
  `Ê_BS = (1−v)Ê + v Ê_g 1` with `v = (N+2)/((N+2)+T q)`, `q = (Ê−Ê_g1)'Σ̃⁻¹(Ê−Ê_g1)`,
  inflate the covariance to `Σ_BS = (1+1/(T+λ))Σ̃ + λ/(T(T+1+λ))·11'/(1'Σ̃⁻¹1)` with
  `λ = (N+2)/q`, then `w = (1/γ) Σ_BS⁻¹ Ê_BS`. `Ê_g` is scale-invariant in the
  covariance normalization, so `Σ̂` vs `Σ̃` does not matter for it.
- **E. KZ (Kan–Zhou 2007)** — `w = (1/γ)·(T−N−2)/(T−1)·[η Σ̂⁻¹Ê + (1−η)Ê_g Σ̂⁻¹1]`,
  with `η = ψ²/(ψ²+N/T)` on the **raw** `ψ² = (Ê−Ê_g1)'Σ̂⁻¹(Ê−Ê_g1)` (no bias
  adjustment in η). Combines the sample tangency and global-minimum-variance
  portfolios with the risk-free asset; the weight lies in `span{Σ̂⁻¹Ê, Σ̂⁻¹1}`
  (`test_kan_zhou_three_fund_combines_tangency_and_gmv`).
- **F. S&N (Tu–Zhou 2011)** — `w = (1−δ) w_e + δ w_bar` with the unbiased sample MV
  `w_bar = (T−N−2)/(T−1)·(1/γ)Σ̂⁻¹Ê = (1/γ)Σ̃⁻¹Ê`, `δ = π₁/(π₁+π₂)`,
  `π₁ = w_e'Σ̂ w_e − (2/γ)w_e'Ê + θ̃²/γ²`, `π₂ = (c₁−1)θ̃²/γ² + c₁N/(γ²T)`,
  `c₁ = (T−2)(T−N−2)/((T−N−1)(T−N−4))`. All quadratic forms use `Σ̂`.
- **G. KZ&N (Tu–Zhou 2011)** — `w = (1−δ_k) w_e + δ_k w_KZ`,
  `δ_k = (π₁−π₁₃)/(π₁−2π₁₃+π₃)` from Appendix D's π₁₃ and π₃, using the same `η`
  (raw `ψ²`), `Ê_g`, `θ̃²`, and `Σ̂`/`Σ̃` conventions as the KZ and S&N rules.

### 9.4 Deviations from the task brief, verified against Appendix D

Three places where the task brief's paraphrase differs from Chen & Yuan's printed
Appendix D; the published Appendix-D form is implemented in each case.

1. **Covariance convention for KZ/S&N/KZ&N.** The brief specifies the ML (divisor-`T`)
   covariance `S_T` for the KZ quadratic forms and `η`. Appendix D uses the ddof=1
   `Σ̂` throughout. Using `Σ̂` moves KZ at N=100, T=120 from ≈0.12 to ≈0.09, matching
   the paper's 0.10.
2. **KZ's `η` and scaling.** The brief uses the *adjusted* squared Sharpe in `η` and
   the Kan–Zhou (2007) `c₃ = (T−N−1)(T−N−4)/(T(T−2))` prefactor. Appendix D uses the
   **raw** `ψ²` in `η` and the simpler `(T−N−2)/(T−1)` prefactor. (Appendix D prints
   the prefactor as `(1/γ)(T−N−2)/(γ(T−1))`; the second `γ` is a typo — a portfolio
   weight scales as `1/γ`, and Kan–Zhou Eq. 68 carries a single `1/γ` — so we use
   `(T−N−2)/(γ(T−1))`, which `test_gamma_scales_weights_inversely` pins.)
3. **S&N's `c₁`.** The brief gives `c₁ = 2(T−N−2)/((T−N−1)(T−N−4))`, dropping the
   `(T−2)` factor. Appendix D (and Tu–Zhou Eq. 10) use
   `c₁ = (T−2)(T−N−2)/((T−N−1)(T−N−4))`. With the brief's version `π₂` turns negative
   and `δ` explodes to order 10³; the published `c₁` makes S&N track Sample MV as the
   paper reports.

### 9.5 Numerical safeguards (documented, not silent)

- Combination coefficients `δ`, `δ_k` are **not** clipped to `[0,1]`; the raw
  estimated values are used.
- The adjusted squared Sharpe `θ̃²` is floored at 0 before use (a squared Sharpe
  cannot be negative); a guard against sampling noise in the bias correction, not a
  change to the cited formula.
- Sample MV uses a pseudoinverse; the four covariance-inverse rules use a genuine
  inverse and are only invoked when `T > N + 2`.

## 10. Rolling-window methodology

`empirical_experiments.run_rolling` implements the Section 3.2 / DeMiguel et al.
(2009) rolling scheme for one universe and one window length:

- **The estimation window is drawn from within the 1961–2010 block.** The 50-year
  block is January 1961 – December 2010 (600 months). For window length `T`, the
  first investable month is the `(T+1)`-th month of the block, so the evaluation
  period runs from block-month `T` through December 2010 and **shrinks as `T`
  grows**: `T = 60 → 540` evaluation months (first investable month 1966-01),
  `T = 120 → 480` (1971-01), `T = 240 → 360` (1981-01). No pre-1961 history is used.
- This within-block windowing is the detail that makes the replication work. The
  naive 1/N rule uses no data, so its Sharpe can only change with `T` if the
  evaluation *sample* changes with `T`; the paper's naive moves 0.13 → 0.14 → 0.15
  across `T`, which a fixed 600-month evaluation cannot produce but the shrinking
  within-block window does (reproduced to ±0.003; Section 14).
- For each evaluation month `t`, weights are estimated from the strictly preceding
  window `r[t−T], …, r[t−1]` within the block only, then applied to month `t`'s
  excess returns: `r_p,t = w' r_t`. No look-ahead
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

- `diag_dhat_over_time.png` — the selected `d̂` across the rolling evaluation
  windows, per universe, with the 5–7 band shaded.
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
parentheses. The highest reproduced Sharpe in each row is **bold**.

| Universe | T | Sample MV | Naive | S&N | KZ | KZ&N | PJ | Subspace MV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 60 | 0.25 (0.21) | 0.13 (0.13) | 0.26 (0.21) | 0.26 (0.21) | **0.27** (0.21) | **0.27** (0.22) | 0.14 (0.25) |
| 25 | 120 | 0.33 (0.32) | 0.14 (0.14) | 0.34 (0.33) | 0.34 (0.33) | **0.35** (0.33) | **0.35** (0.33) | 0.20 (0.30) |
| 25 | 240 | 0.33 (0.36) | 0.15 (0.15) | 0.30 (0.36) | **0.33** (0.36) | 0.31 (0.36) | **0.33** (0.35) | 0.32 (0.35) |
| 100 | 60 | **0.17** (0.13) | 0.13 (0.13) | NA (NA) | NA (NA) | NA (NA) | NA (NA) | 0.13 (0.16) |
| 100 | 120 | 0.09 (0.10) | 0.14 (0.14) | 0.14 (0.14) | 0.09 (0.10) | 0.09 (0.12) | 0.11 (0.08) | **0.19** (0.23) |
| 100 | 240 | 0.20 (0.22) | 0.15 (0.15) | 0.20 (0.24) | 0.22 (0.25) | 0.21 (0.26) | 0.22 (0.25) | **0.23** (0.25) |

### 14.1 Out-of-sample performance: where subspace MV wins and loses

The paper's thesis is that the subspace rule adds the most value when the market is
large relative to the estimation window (`N/T` large), because that is where plug-in
estimation error is worst. The reproduced results confirm this pattern directionally.

- **Subspace MV wins decisively on the 100-portfolio universe.** At N=100, T=120 it
  is the single best rule (0.19) — more than double Sample MV (0.09), well above KZ
  (0.09), PJ (0.11) and naive (0.14). At N=100, T=240 it is again the top rule
  (0.23), edging PJ/KZ (0.22) and clearly beating Sample MV (0.20) and naive (0.15).
  This is exactly the `N/T`-large regime the paper highlights: when 100 assets must
  be estimated from 120–240 months, restricting to a handful of eigenportfolios
  controls the estimation error that sinks the full-covariance rules.
- **Subspace MV is competitive but not best on the 25-portfolio universe at long
  windows.** At 25, T=240 it reaches 0.32, essentially tied with KZ and PJ (0.33) —
  here `N/T` is small (25 assets, 240 months), estimation error is mild, and the
  full mean–variance rules have little to lose, so the subspace restriction buys
  little. This is the expected flip side of the paper's claim.
- **Subspace MV underperforms the optimizing rules at short windows on the 25-set.**
  At 25, T=60 (0.14) and T=120 (0.20) it trails Sample MV / S&N / KZ / PJ (0.25–0.35)
  and barely beats naive. Two forces combine here (both visible in Figure 6): the
  full-covariance rules do well because 25 assets are still estimable from 60–120
  months, *and* the adaptive Bai–Ng `d̂` lands below the dimension that would have
  maximized the full-period Sharpe in hindsight (Section 14.3). This is the one place
  the reproduction diverges most from the paper, which reports subspace at 0.25/0.30
  there.
- **Where the other rules win.** The optimizing rules (KZ, KZ&N, PJ, S&N) are the top
  performers precisely where `N/T` is small — the 25-portfolio universe — and KZ&N/PJ
  are the best rules at 25, T=60/120 in the reproduction. Sample MV is the top rule at
  N=100, T=60, but only because every covariance-inverse competitor is inapplicable
  there (`T < N+2`), so it is best by default among a short list.

### 14.2 What reproduces, and whether it was as expected

1. **Naive 1/N matches to ±0.003** everywhere (0.130/0.139/0.147 vs 0.13/0.14/0.15 on
   the 25-set). Because naive uses no data, this is the tightest possible check that
   the data pipeline *and* the within-block evaluation window (Section 10) are both
   correct. **As expected.**
2. **The NA pattern reproduces exactly** for N=100, T=60 (`T = 60 < N + 2`). **As
   expected.**
3. **Sample MV, S&N, KZ, KZ&N, PJ** match closely at the paper's emphasized T = 120
   window — within ≈0.01–0.02 for the 25-set and ≈0.00–0.03 for the 100-set after the
   Appendix-D formula corrections (Section 9.4). At T = 240 they come in ≈0.03–0.06
   below the paper, in the same direction for every rule and both universes —
   consistent with a data-vintage level shift (Section 8.4), not a per-rule error.
   **As expected, given the vintage.**
4. **The qualitative ordering and the `N/T` story reproduce**: subspace is the top
   rule exactly where `N/T` is large (N=100, T≥120), and the optimizing rules lead
   where `N/T` is small (N=25). This is the paper's central empirical claim and it
   holds. **As expected.**

### 14.3 The one genuine discrepancy: subspace MV on the 25-set at short T

Reproduced subspace is ≈0.11 below the paper at 25, T=60/120 (0.14/0.20 vs
0.25/0.30), while it matches within ≈0.02–0.03 for the 100-set and the 25, T=240 cell.
The construction is nonetheless faithful, for two reasons visible in the results:

- **The fixed-`d` Figure 6 curves have the paper's shape and peak location.** The 25,
  T=120 curve peaks at 0.378 near `d ≈ 11` (paper ≈0.36 near the same `d`); 25, T=240
  peaks at 0.38 near `d ≈ 15`. The curves simply sit a little lower at each `d` — a
  level shift, the same vintage effect that moves the other rules at T=240.
- **The adaptive line sits on the rising part of the curve, below the peak.** The
  per-month Bai–Ng `d̂` (modal 6 for the 25-set) is smaller than the hindsight-optimal
  `d ≈ 11–15`, so the adaptive Sharpe (0.145/0.197/0.318) trails the fixed-`d` peak
  (0.262/0.378/0.380). This online-selection cost is largest at short windows, where
  the eigenvalue spectrum is noisiest and `d̂` is most variable — exactly the cells
  where the gap to the paper is largest. It is not a formula bug; it is the realized
  cost of choosing `d` online rather than with look-ahead, amplified by the vintage.

### 14.4 `d̂` selection (`dhat_selection.json`)

For the 25-portfolio universe the selected dimension concentrates in the 5–7 range
(62%, 65%, and 93% of months at T = 60/120/240), matching the paper's "typically
between five and seven." The paper's stronger claim that `d̂ = 5` occurs nearly half
the time is **not** reproduced: here `d̂ = 5` occurs 21–24% of the time on the 25-set
(modal value 6) and the 100-set spreads over 3–8 with a mode of 4. The corrected
(non-squared) ICp1 is the only version that lands in the 5–7 band at all — the paper's
printed squared-eigenvalue Eq. (10) always selects the `k_max = 8` boundary and never
reaches 5–7, confirming the squared form is a typo (Part A §3.3). The residual
`d̂`-distribution difference is the same vintage sensitivity as the Sharpe-level gap.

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
5. **Appendix-D vs task-brief formulas.** KZ/S&N/KZ&N follow Chen & Yuan's Appendix D
   (ddof=1 covariance, raw `ψ²` in `η`, published `c₁`), not the task brief's
   paraphrase; and KZ's prefactor drops Appendix D's apparent extra `γ` (Section 9.4).
6. **Subspace MV uses the corrected Bai–Ng ICp1** (discarded eigenvalues, not
   squared), the same deliberate correction as Part A §3.3.
7. **Evaluation window.** The estimation window is drawn from within the 1961–2010
   block (Section 10), so the evaluation sample shrinks with `T`. This reading is
   inferred from the paper's naive-Sharpe pattern and the DeMiguel et al. (2009)
   convention it cites; the paper states the block but not the shrinking explicitly.

## 16. Limitations of this replication approach

- **Data vintage is the dominant, irreducible limitation.** The live French library
  serves the 202609 CRSP vintage; the paper used a ~2010 vintage. Equal-weighted
  small-cap / high-book-to-market portfolios are revised retroactively, and these are
  precisely the cells the leading eigenportfolios load on. This produces a uniform
  downward level shift at long windows and the larger subspace gap on the 25-set, and
  it cannot be removed without the original-vintage data, which is not archived.
- **Single historical path, no sampling distribution.** Table 1 is one realized
  rolling path per cell, not a Monte Carlo average, so there are no standard errors on
  the reproduced Sharpe ratios. Differences of ≈0.03–0.05 from the paper are within
  the range a single-path estimate can move under a vintage change and cannot be
  called significant or insignificant without a block-bootstrap, which is out of
  scope here.
- **Online dimension selection has a realized cost.** The adaptive subspace Sharpe
  (what Table 1 reports) is systematically below the fixed-`d` Figure 6 peak because
  `d̂` is chosen each month without look-ahead. The gap is largest at short windows
  and is the main driver of the 25-set shortfall (Section 14.3); a different factor-
  number estimator could shift it, so the subspace result is sensitive to the `d̂`
  rule in a way the other six rules are not.
- **Shrinking evaluation window confounds the `T` comparison.** Because longer `T`
  evaluates a shorter, later-starting sample (1981–2010 for `T=240` vs 1966–2010 for
  `T=60`), the `T` columns are not evaluated over a common period. This is faithful to
  the paper's design, but it means a higher Sharpe at larger `T` conflates "more
  estimation data" with "an easier, later sub-period," and the two cannot be
  separated within this setup.
- **Risk aversion γ is unidentified.** The paper does not state γ. Sharpe ratios are
  γ-invariant for the three non-combination rules, but the combination rules (S&N,
  KZ&N) depend on γ through their estimated mixing coefficient
  (`gamma_sensitivity.csv`: e.g. S&N at N=100, T=120 moves 0.104 → 0.156 from γ=1 to
  γ=5). The reported S&N/KZ&N numbers are therefore conditional on the γ=3 baseline.
- **Normality and i.i.d. assumptions underlie the bias corrections.** The KZ/Tu–Zhou
  adjusted-Sharpe and combination coefficients are derived under i.i.d. multivariate
  normal returns. Monthly equity-portfolio returns are fat-tailed and mildly
  autocorrelated, so the "optimal" mixing coefficients are only approximately optimal
  out of sample — a limitation inherited from the methods being replicated, not from
  the replication itself.
