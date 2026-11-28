# Replication report: Chen & Yuan (2016), Section 3.1

This document compares each reproduced result with the paper, lists unresolved
assumptions, and explains discrepancies. Scientific fidelity is prioritized over
visually matching the published figures; no parameter was tuned to hit a target.

Run configuration for the numbers below (unless noted):
`python scripts/run_experiments.py --calib data/ff_calibration.json --out results`
with the default seed `20240517`, 1000 reps for Figure 2, 200 for Figure 3,
1000 for the d̂-frequency experiment, 600 evaluation months for Figure 5.

---

## 1. Data calibration

- **Source**: Kenneth French Data Library, `F-F_Research_Data_Factors_CSV.zip`,
  monthly block.
- **Window**: July 1963 – August 2007 inclusive = **530 months** (matches
  44 years × 12 + 2). The parser keeps only 6-digit `YYYYMM` rows, excluding the
  annual block.
- **Calibrated factor moments** (percent per month, `ddof=1` covariance):

  | Factor | Mean (%) | Monthly vol (%) |
  | ------ | -------- | --------------- |
  | Mkt-RF | 0.480 | 4.376 |
  | SMB | 0.223 | 3.195 |
  | HML | 0.449 | 2.777 |

  These agree with widely reported French-factor statistics for this window.

---

## 2. Resolved ambiguities and conventions

### 2.1 Return units and the "20% volatility" statement (the central ambiguity)

The paper says `Σ_ε` is diagonal with entries drawn from **Uniform(0.10, 0.30)**
"to yield an average cross-sectional volatility of 20%." Taken literally in
decimal return units this is inconsistent: a mean idiosyncratic *variance* of
0.20 would be a 44.7% idiosyncratic volatility, and total asset volatility would
be even larger.

The consistent reading, which we adopt, is the **percent-units convention**
inherited from the French data (factors are published in percent):

- Idiosyncratic entries are **variances in percent²**, mean ≈ 0.20 %².
- Idiosyncratic volatility ≈ √0.20 ≈ 0.447 % per month (small, as intended —
  these are *idiosyncratic* residuals, not total risk).
- Total asset volatility is dominated by the factor part. With a market loading
  near 1 and market vol ≈ 4.38 %, mean **monthly** total vol ≈ 5.56 %, hence
  mean **annualized** total vol ≈ 5.56 × √12 ≈ **19.3 % ≈ 20 %**.

So "average cross-sectional volatility of 20%" is the **annualized total asset
volatility**, and it falls out of the calibration automatically — no tuning. The
`test_implied_annualized_volatility_near_20pct` test asserts this band.

This also means the idiosyncratic variance range is used **as variances** (the
"residual variance vs volatility" question raised in the brief): the numbers
0.10–0.30 are variances, consistent with the paper calling `Σ_ε` a
"variance–covariance matrix" with those "diagonal elements."

### 2.2 Risk-aversion coefficient γ

Sharpe ratios are scale-invariant in γ, but holdings (Figure 4) and turnover
(Figure 5) are not. We fix **γ = 1.0** throughout and document it. Changing γ
rescales all holdings and turnover by 1/γ uniformly for both the subspace and
sample rules, so the *relative* stability comparison (the paper's actual claim)
is unaffected.

### 2.3 Corrected Bai–Ng criterion

The paper's printed Eq. (10) sums **squared** eigenvalues inside the log, which
is an apparent typo relative to Bai & Ng (2002). We use the verified ICp1 form
given in the task brief:

```
IC(k) = log( Σ_{j>k} λ_j ) + k (N+T)/(NT) · log( NT/(N+T) )
d̂ = argmin_{1≤k≤8} IC(k)
```

The residual term sums the **discarded** eigenvalues (indices > k), not squared.
`test_bai_ng_penalty_and_residual_formula` pins this formula exactly, and
`test_bai_ng_recovers_three_factors_synthetic` checks it recovers K=3 on a known
spiked covariance.

### 2.4 Monte Carlo design

Each repetition redraws a fresh market (loadings `B` and idiosyncratic
variances) **and** a fresh return panel, then evaluates every rule on that draw's
true population moments. This matches "averaged over 1000 simulated data sets."
Per-repetition seeds are derived from a root seed via a `default_rng` spawn so
runs are fully reproducible.

### 2.5 `ddof` and linear algebra

Sample covariance uses `ddof = 1` (the paper's `1/(T−1)`). The oracle portfolio
solves `Σ w = μ` with `np.linalg.solve`; the sample rule uses
`np.linalg.pinv` (Moore–Penrose) so the N ≥ T singular case is handled; the
subspace rule uses the symmetric eigendecomposition `np.linalg.eigh`.

---

## 3. Figure-by-figure comparison

### Figure 2 — dimensionality vs relative efficiency

1000 reps per cell, d from 1 to N. Observed peak location and relative
efficiency:

| N | T | peak d | rel.eff at d=3 | naive rel.eff |
| --- | --- | --- | --- | --- |
| 25 | 60 | **3** | 0.755 | 0.537 |
| 25 | 120 | **3** | 0.876 | 0.537 |
| 25 | 240 | **3** | 0.937 | 0.537 |
| 100 | 60 | **3** | 0.761 | 0.536 |
| 100 | 120 | **3** | 0.868 | 0.536 |
| 100 | 240 | **3** | 0.934 | 0.537 |

**Check: PASS.** The peak is exactly at d=3 in all six cells, matching the
paper's "ideal balance … achieved when d = 3." Relative efficiency rises with T
(longer estimation window → less estimation error), and the subspace curve sits
above the naive line over a wide range of d, as the paper emphasizes. The N=100,
T=60 panel shows the sharp collapse near d = T = 60 where the sample covariance
becomes singular — the estimation-error blowup the paper describes.

Agreement with the paper's plotted efficiency levels is close: e.g. the paper's
N=25, T=240 panel peaks near ~0.93 and ours is 0.937; N=100, T=240 peaks near
~1.0 in the paper and ~0.93 here (the paper's top axis label reaches 1.0; the
small gap is consistent with Monte Carlo noise and calibration differences — see
§4).

### Adaptive d̂ frequency

- Paper: d̂ = 3 in **953/1000** runs at the comparable configuration.
- This replication (N=100, T=120, 1000 reps, corrected Bai–Ng ICp1): d̂ = 3 in
  **1000/1000** runs.

**Check: PASS (same qualitative finding).** We select d=3 even more consistently
than the paper. Two reasons the fraction is higher: (a) our simulated factor
structure has a very clean 3-spike eigenvalue gap (α = 0, diagonal `Σ_ε`), so the
criterion rarely misfires; (b) the paper's exact penalty (its printed Eq. 10 vs.
the corrected ICp1) and any additional noise in their setup could admit a few
more off-3 selections. The regression test requires only a strong majority
(≥ 0.80) to stay robust to seed and tolerance.

### Figure 3 — Sharpe comparison vs market size

200 reps per (T, N). Mean population Sharpe:

| T | metric | N=25 | N=50 | N=75 | N=100 | N=125 |
| --- | --- | --- | --- | --- | --- | --- |
| 60 | oracle | 0.259 | 0.259 | 0.259 | 0.259 | 0.259 |
| 60 | subspace | 0.197 | 0.197 | 0.197 | 0.200 | 0.185 |
| 60 | naive | 0.139 | 0.140 | 0.139 | 0.139 | 0.139 |
| 60 | sample | 0.070 | 0.034 | 0.038 | 0.069 | 0.078 |
| 120 | subspace | 0.224 | 0.223 | 0.225 | 0.225 | 0.224 |
| 120 | sample | 0.114 | 0.076 | 0.047 | 0.027 | 0.017 |
| 240 | subspace | 0.241 | 0.243 | 0.245 | 0.241 | 0.243 |
| 360 | subspace | 0.247 | 0.248 | 0.247 | 0.247 | 0.249 |

**Check: PASS (qualitative).** The ordering oracle ≥ subspace > naive holds in
every cell, subspace tracks the oracle closely and improves with T, and sample
MV degrades as N grows while recovering as T grows — all matching the paper's
Figure 3.

Discrepancy in absolute level: the paper's oracle Sharpe is ~0.45–0.55 per
panel; ours is ~0.259 and flat. This is **pinned by the calibration, not a bug**:
with α = 0 the asset-space oracle Sharpe converges to the factor-space maximum
Sharpe `sqrt(μ_fᵀ Σ_f⁻¹ μ_f)`, which equals 0.259 for the July 1963–Aug 2007
French moments. Our oracle asset Sharpe (0.2592) matches the factor bound
(0.2594) to three decimals, confirming the model is correct. The paper's higher
level implies a different effective factor Sharpe (e.g. a different units scaling
or factor-moment handling; see §4). We did **not** rescale to match, per the
"scientific fidelity over visual match" instruction.

One minor ordering difference: in the paper's T=60 panel sample MV starts above
naive at small N, whereas here sample MV is below naive throughout. This follows
from the same lower oracle/factor Sharpe — with less priced signal, the
noisy sample plug-in rule loses to 1/N even at N=25, consistent with
DeMiguel et al.'s "need ~3000 months" observation.

### Figure 4 — holdings (N=100, T=120, single representative draw, d̂=3)

**Check: PASS.** Left panel: sample MV holdings swing across roughly [−15, +19]
while subspace MV holdings sit tightly near zero. Right panel: subspace holdings
line up along the 45° line against the oracle holdings (with mild shrinkage
toward zero at the extremes). This is exactly the stability story of the paper's
Figure 4. Absolute holding magnitudes depend on γ (= 1.0 here); the stability
*contrast* does not.

### Figure 5 — turnover (N=100, 50-year rolling evaluation = 600 months)

Median monthly turnover:

| T | subspace | sample | ratio sample/subspace |
| --- | --- | --- | --- |
| 120 | ≈ 0.010 | ≈ 72 | ~7,000× |
| 240 | ≈ 0.0051 | ≈ 2.5 | ~500× |

**Check: PASS.** On the log scale, subspace turnover clusters near 10⁻² while
sample turnover is orders of magnitude larger, reproducing the paper's Figure 5
contrast (and even its axis ranges: T=120 spanning ~1e-3…1e3, T=240 ~1e-2…few).
The subspace rule is far more stable, as claimed.

---

## 4. Unresolved assumptions and known discrepancies

1. **Absolute Sharpe / oracle level (Figure 3).** Our oracle Sharpe (0.259
   monthly) equals the factor-space max Sharpe implied by the French calibration.
   The paper reports ~0.45–0.55. The discrepancy is not reconciled: the paper
   does not state its exact units scaling or whether factor moments are
   demeaned/annualized differently. We keep the calibration-implied value rather
   than tuning a scale factor. All *relative* and *ordering* results — which are
   the paper's substantive claims — reproduce regardless of this level.

2. **Residual variance vs volatility.** Resolved as variances in percent² under
   the percent-units convention (§2.1); the "20%" is annualized total volatility.
   This is the most self-consistent reading but the paper's wording is genuinely
   ambiguous, so it remains an interpretation rather than a certainty.

3. **Figure 3 market-size grid.** Section 3.1 prose lists N ∈ {25, 100}, but the
   plotted Figure 3 x-axis spans ~25–125. We use N ∈ {25, 50, 75, 100, 125} to
   match the plotted grid; the exact plotted node spacing is inferred from the
   figure, not stated in the text.

4. **Bai–Ng penalty form.** We use the corrected ICp1 (discarded eigenvalues,
   not squared) per the task brief, which differs from the paper's printed
   Eq. (10). This is the deliberate "critical correction" and explains why our
   d̂=3 frequency (1000/1000) exceeds the paper's (953/1000).

5. **Representative-draw figures (4 and single-path 5).** The paper shows "a
   typical example." Our Figures 4 and 5 use one fixed seed; a different seed
   gives a qualitatively identical but numerically different picture. The
   regression tests therefore assert robust qualitative properties (stability,
   turnover gap), not exact values.

6. **Risk aversion γ = 1.0.** Documented and fixed. Holdings and turnover scale
   as 1/γ uniformly across rules, so the comparisons are γ-invariant; Sharpe
   ratios are γ-invariant by construction.

---

## 5. Test outcomes

- Fast unit suite (`pytest -m "not slow"`): **22 passed** — formulas, shapes,
  sample-moment convergence, population covariance `Σ = B Σ_f Bᵀ + Σ_ε`,
  eigenvalue ordering, pseudoinverse behavior, Sharpe definition and
  scale-invariance, oracle-Sharpe maximality, corrected Bai–Ng formula and a
  known synthetic 3-factor recovery, the 20%-annualized-vol units check, and
  seed reproducibility.
- Simulation-level regression suite (`pytest -m slow`): **9 passed** — Figure 2
  peak near d=3 for all six cells, adaptive d̂=3 majority, Figure 3 Sharpe
  ordering, and Figure 5 turnover gap. All use Monte Carlo tolerance bands, not
  exact equality, and none hardcode expected outputs into the simulation.

Total: **31 passed.**
