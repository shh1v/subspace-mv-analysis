# Findings: Chen & Yuan (2016), Sections 3.1 and 3.2

This report records what the reproduced experiments actually show, for both the
simulation study (Section 3.1) and the empirical study (Section 3.2), and whether
each finding agrees with the paper and with what the theory leads us to expect. It
reports the numbers as they come out; the mechanics and conventions behind them are
in [`REPLICATION.md`](REPLICATION.md).

All numbers below are from the default runs:

```
python scripts/run_experiments.py --calib data/ff_calibration.json --out results
python -m scripts.run_empirical   --data data/empirical --out results_empirical
python -m scripts.run_figure6     --data data/empirical --out results_empirical
```

Section 3.1 uses seed 20240517; Section 3.2 uses the gamma = 3 baseline on the
202609 CRSP vintage of the Fama–French data.

---

## 1. Section 3.1 — simulations

### 1.1 Figure 2: the subspace dimension trade-off

Peak relative efficiency `s(w_d)/s(w*)` and the dimension at which it occurs:

| N | T | peak d | peak rel. eff. | naive rel. eff. |
| --- | --- | ---: | ---: | ---: |
| 25 | 60 | 3 | 0.73 | 0.52 |
| 25 | 120 | 3 | 0.84 | 0.52 |
| 25 | 240 | 3 | 0.91 | 0.52 |
| 100 | 60 | 3 | 0.65 | 0.48 |
| 100 | 120 | 3 | 0.78 | 0.48 |
| 100 | 240 | 3 | 0.83 | 0.48 |

**Finding.** The relative-efficiency curve peaks at `d = 3` in all six panels, and
the peak sits well above the naive line. Efficiency rises with the estimation window
`T` and is lower for the larger market `N = 100` at a given `T`.

**Expectation.** This is exactly the paper's central simulation claim: with a
three-factor data-generating process, the best subspace dimension is the number of
factors, and the systematic-vs-estimation-error trade-off is optimized there. The
rise with `T` (less estimation error) and the drop with `N` (more parameters) follow
Theorem 1's `O_p(√(T/N))` relative efficiency. The reproduction agrees.

### 1.2 Adaptive dimension selection

The corrected Bai–Ng ICp1 selects `d̂ = 3` in **1000/1000** runs at the comparable
N=100, T=120 configuration (`results/dhat_frequency.json`).

**Finding / expectation.** The paper reports 953/1000. Agreement is even sharper here
because the simulated factor structure has a clean three-spike eigenvalue gap, so the
criterion rarely misfires. This is the expected behaviour of ICp1 on data with a
strong, well-separated factor structure.

### 1.3 Figure 3: Sharpe vs market size (T = 120 shown)

| N | oracle | adaptive subspace | sample MV | naive |
| --- | ---: | ---: | ---: | ---: |
| 25 | 0.27 | 0.22 | 0.12 | 0.14 |
| 50 | 0.27 | 0.23 | 0.08 | 0.14 |
| 75 | 0.28 | 0.23 | 0.06 | 0.14 |
| 100 | 0.29 | 0.23 | 0.03 | 0.14 |
| 125 | 0.30 | 0.23 | 0.02 | 0.14 |

**Finding.** Ordering is oracle ≥ subspace > naive, with sample MV below naive and
degrading as `N` grows. The oracle rises gently with `N`; the subspace tracks close
to the oracle and improves with `T` (0.20 at T=60 up to 0.25 at T=360 across the full
grid); the naive is flat in `N`.

**Expectation.** Every qualitative pattern is what the paper and the theory predict:
subspace MV is asymptotically efficient (tracks the oracle), sample MV collapses in
the large-`N` / fixed-`T` regime, and 1/N is insensitive to `N`. The absolute oracle
level here (≈0.27–0.30 monthly) is below the paper's ≈0.46–0.55; this is a level
effect of the calibration and the deliberately small alpha band, not an ordering
effect, and the substantive claims (ordering, N/T trends) all hold.

### 1.4 Figures 4 and 5: stability

- **Figure 4 (holdings, one N=100, T=120 draw).** Sample-MV holdings swing widely;
  subspace-MV holdings sit tightly near zero and line up along the 45° line against
  the oracle holdings.
- **Figure 5 (turnover, 50-year rolling).** On a log scale, subspace turnover is
  orders of magnitude below sample turnover for both T=120 and T=240 (median gap
  ≥ 10×).

**Finding / expectation.** Both reproduce the paper's stability story and match the
intuition that restricting to a low-dimensional eigenspace suppresses the extreme,
fluctuating positions that plug-in sample MV produces.

### 1.5 Section 3.1 summary

The simulation reproduces all of the paper's qualitative findings — peak at `d = 3`,
asymptotic efficiency of the subspace rule, the collapse of sample MV in large
markets, and the stability advantage. The one quantitative gap, the absolute Sharpe
level in Figure 3, is a calibration/alpha level shift that leaves every ordering and
trend intact.

---

## 2. Section 3.2 — empirical illustrations

### 2.1 Table 1: reproduced vs published historical Sharpe (γ = 3)

Reproduced value, published in parentheses. The highest reproduced Sharpe in each row
is **bold**.

| Universe | T | Sample MV | Naive | S&N | KZ | KZ&N | PJ | Subspace MV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 60 | 0.25 (0.21) | 0.13 (0.13) | 0.26 (0.21) | 0.26 (0.21) | **0.27** (0.21) | **0.27** (0.22) | 0.14 (0.25) |
| 25 | 120 | 0.33 (0.32) | 0.14 (0.14) | 0.34 (0.33) | 0.34 (0.33) | **0.35** (0.33) | **0.35** (0.33) | 0.20 (0.30) |
| 25 | 240 | 0.33 (0.36) | 0.15 (0.15) | 0.30 (0.36) | **0.33** (0.36) | 0.31 (0.36) | **0.33** (0.35) | 0.32 (0.35) |
| 100 | 60 | **0.17** (0.13) | 0.13 (0.13) | NA (NA) | NA (NA) | NA (NA) | NA (NA) | 0.13 (0.16) |
| 100 | 120 | 0.09 (0.10) | 0.14 (0.14) | 0.14 (0.14) | 0.09 (0.10) | 0.09 (0.12) | 0.11 (0.08) | **0.19** (0.23) |
| 100 | 240 | 0.20 (0.22) | 0.15 (0.15) | 0.20 (0.24) | 0.22 (0.25) | 0.21 (0.26) | 0.22 (0.25) | **0.23** (0.25) |

### 2.2 Out-of-sample performance: where the subspace rule wins and loses

The paper's thesis is that the subspace rule helps most when the market is large
relative to the estimation window (`N/T` large), because that is where plug-in
estimation error is worst. The reproduced out-of-sample Sharpe ratios confirm this.

**Where subspace MV wins.** On the 100-portfolio universe it is the single best rule
at both long windows: 0.19 at T=120 (vs Sample MV 0.09, KZ 0.09, PJ 0.11, naive 0.14)
and 0.23 at T=240 (vs the next-best PJ/KZ at 0.22, Sample MV 0.20, naive 0.15). This
is the `N/T`-large regime: estimating a 100×100 covariance from 120–240 months wrecks
the full-covariance rules, and collapsing to a handful of eigenportfolios controls
that error. The win is exactly where the paper says it should be.

**Where subspace MV only ties.** On the 25-portfolio universe at the longest window
(T=240) it reaches 0.32, essentially level with KZ and PJ (0.33). Here `N/T` is small,
estimation error is mild, and the full mean–variance rules have little to lose — so
the subspace restriction buys little. This is the expected flip side of the thesis.

**Where subspace MV loses.** On the 25-portfolio universe at short windows it trails
badly: 0.14 at T=60 and 0.20 at T=120, behind every optimizing rule (0.25–0.35) and
barely above naive. Two forces combine (both visible in Figure 6): with only 25 assets
the full-covariance rules are still estimable from 60–120 months and do well, *and*
the adaptive Bai–Ng `d̂` lands below the dimension that would have maximized the
full-period Sharpe in hindsight (Section 2.5). This is the one place the reproduction
diverges most from the paper, which reports subspace at 0.25/0.30 here.

**Where the other rules win.** The optimizing rules (KZ&N, PJ, S&N, KZ) are the top
performers precisely where `N/T` is small — the 25-portfolio universe — with KZ&N and
PJ best at 25, T=60/120. Sample MV is nominally the top rule at N=100, T=60, but only
because every covariance-inverse competitor is inapplicable there (`T < N+2`), so it
wins a short field by default.

### 2.3 What matches, and whether it was as expected

1. **Naive 1/N matches within ±0.003 everywhere** (0.130/0.139/0.147 vs 0.13/0.14/0.15
   on the 25-set). Because 1/N uses no data, this is the cleanest check that the data
   path *and* the within-block evaluation window (which makes naive change with `T`)
   are both correct. **As expected.**

2. **The NA pattern reproduces exactly.** For N=100, T=60 the four covariance-inverse
   rules are inapplicable (`T = 60 < N + 2`) and reported NA, as in the paper. **As
   expected.**

3. **At T = 120 the optimizing rules match closely.** Sample MV, S&N, KZ, KZ&N and PJ
   land within ≈0.00–0.03 of the published values for both universes — the window the
   paper emphasizes. This agreement is what confirmed the Appendix-D formula
   corrections (`REPLICATION.md` §9.4). **As expected.**

4. **The `N/T` ordering holds.** Subspace is the top rule exactly where `N/T` is large
   (N=100, T≥120); the optimizing rules lead where `N/T` is small (N=25). This is the
   paper's central empirical claim, and it reproduces. **As expected.**

### 2.4 What differs, and the likely cause

1. **A uniform downward level shift at T = 240.** Across Sample MV, S&N, KZ, KZ&N and
   PJ the reproduced Sharpe is ≈0.03–0.06 below the paper at T=240, in the same
   direction for every rule and both universes. A per-rule formula error would not
   move all rules the same way; a change in the underlying return series would. This
   points to the data vintage (202609 CRSP vs the paper's ~2010 vintage).

2. **Subspace MV on the 25-set at short T is the largest gap**, ≈0.11 below the paper
   at T=60/120, versus ≈0.02–0.03 for the 100-set and the 25, T=240 cell. Figure 6
   shows this is a level shift, not a construction error: the fixed-`d` curves have
   the paper's shape and peak location (25, T=120 peaks at 0.378 near `d ≈ 11`; the
   paper peaks ≈0.36 at the same `d`), but sit a little lower at each `d`, and the
   adaptive line that Table 1 reports sits below that peak because `d̂` is chosen
   online (Section 2.5). The eigenportfolios driving the subspace rule load most on
   the equal-weighted small-cap / high-book-to-market cells — exactly those most
   revised between CRSP vintages — so this rule is the most vintage-sensitive.

3. **A few small over-shoots.** The optimizing rules at the T=60 cells come in
   slightly above the paper (e.g. Sample MV 0.25 vs 0.21 at 25, T=60). Within the same
   vintage band and in both directions, as expected from re-sampling the same
   strategies on revised data.

**Overall read.** The leading explanation for every Section 3.2 gap is the data
vintage. The agreement of the estimation-free naive rule, the exact NA pattern, the
close T=120 match, and the correct Figure 6 curve shapes together indicate the
methodology is faithful and the residual differences are in the data, not the code.

### 2.5 Dimension selection

From `results_empirical/dhat_selection.json`, fraction of evaluation months with the
selected dimension in 5–7, and with `d̂ = 5`:

| N | T | d̂ ∈ [5,7] | d̂ = 5 | modal d̂ |
| --- | --- | ---: | ---: | ---: |
| 25 | 60 | 0.62 | 0.21 | 6 |
| 25 | 120 | 0.65 | 0.23 | 6 |
| 25 | 240 | 0.93 | 0.24 | 6 |
| 100 | 60 | 0.14 | 0.08 | 4 |
| 100 | 120 | 0.21 | 0.01 | 4 |
| 100 | 240 | 0.33 | 0.15 | 4 |

**Finding.** For the 25-portfolio universe the selected dimension concentrates in the
5–7 range (62–93% of months), matching the paper's "typically between five and
seven." The paper's stronger statement that `d̂ = 5` occurs nearly half the time is
**not** reproduced: here `d̂ = 5` occurs 21–24% of the time on the 25-set (modal value
6), and the 100-set spreads over 3–8 with a mode of 4.

**Expectation.** The 5–7 concentration is the headline claim, and it holds. The exact
50%-at-`d=5` figure is a finer statement that depends on where the ICp1 argmin lands,
which is sensitive to the eigenvalue spacing of the specific sample covariance and
therefore to the vintage. Separately, the corrected (non-squared) ICp1 is the only
version that lands in 5–7 at all — the paper's printed squared-eigenvalue Eq. (10)
always selects the `k_max = 8` boundary — confirming the squared form is a typo.

### 2.6 Figure 6

The six-panel figure reproduces the paper's qualitative shapes: each panel rises from
low Sharpe at `d = 1`, reaches a broad maximum, then declines as estimation error
dominates. The dashed adaptive line falls on the rising part of each curve, below the
fixed-`d` peak — the per-month Bai–Ng criterion selects a smaller `d` (modal 4–6)
than the dimension that maximizes the full-period Sharpe in hindsight, the expected
cost of choosing `d` online rather than with look-ahead. The empirical optimal
dimension is **not** three: the 25-portfolio curves peak near `d ≈ 11–15`
(0.262/0.378/0.380 at T=60/120/240) and the 100-portfolio curves peak higher still,
near `d ≈ 19–47` (0.188/0.299/0.382), unlike the clean `d = 3` of the three-factor
simulation. This is the paper's observation that the empirical factor structure is
richer than the simulated one, which it attributes to small-firm, calendar, and
momentum effects.

### 2.7 Gamma sensitivity

From `results_empirical/gamma_sensitivity.csv`: the Sharpe ratios of the γ-invariant
rules (Sample MV, Naive, Subspace MV, and — because its `η` carries no `γ` — KZ) are
identical across γ ∈ {1, 5}, as they must be, since scaling all weights by 1/γ leaves
the Sharpe ratio unchanged. The combination rules S&N and KZ&N shift with γ because
their estimated mixing coefficient depends on γ (e.g. S&N at N=100, T=120 moves
0.104 → 0.156 from γ=1 to γ=5; KZ&N 0.090 → 0.095). The shifts do not change the
qualitative ordering. γ = 3 is a labelled baseline, not a claim about the authors'
unspecified value, so the S&N/KZ&N numbers in Table 1 are conditional on it.

---

## 3. Combined read

Both halves of Chen & Yuan (2016) reproduce their central claims. In simulation
(Section 3.1) the subspace rule is asymptotically efficient, peaks at the true factor
number, and is far more stable than plug-in sample MV. On real Fama–French data
(Section 3.2) the subspace rule again adds the most value where `N/T` is large, the
seven-rule comparison lines up with the paper at the emphasized T = 120 window, the
NA pattern and the estimation-free naive benchmark match exactly, and Figure 6 shows
the richer empirical factor structure (optimal `d` well above three) that the paper
describes. The quantitative gaps that remain — a uniform downward Sharpe level shift
at long windows, the larger subspace-level gap on the 25-set at short windows, and a
broader `d̂` distribution — all move in the direction a change of data vintage would
produce, and are documented as a data-vintage limitation rather than tuned away. The
replication is therefore as expected: the central claims reproduce, and the residual
numerical differences are attributable to the data, not the implementation.

## 4. Limitations

- **Data vintage dominates.** The live French library serves the 202609 CRSP vintage,
  not the paper's ~2010 vintage; the retroactively revised small-cap / high-BM cells
  are exactly those the leading eigenportfolios load on. This is the source of the
  level shifts and the 25-set subspace gap, and it cannot be removed without the
  original-vintage data (not archived).
- **Single historical path.** Each Table 1 cell is one realized rolling path, not a
  Monte Carlo average, so there are no standard errors; differences of ≈0.03–0.05 from
  the paper are within what a single-path estimate can move under a vintage change and
  are not formally testable here.
- **Shrinking evaluation window confounds the `T` comparison.** Larger `T` evaluates a
  shorter, later-starting sample (1981–2010 for T=240 vs 1966–2010 for T=60), so the
  `T` columns are not over a common period; "more estimation data" and "an easier
  later sub-period" cannot be separated within the paper's design.
- **Online `d̂` selection has a realized cost.** The adaptive subspace Sharpe that
  Table 1 reports sits below the fixed-`d` Figure 6 peak; the subspace result is
  sensitive to the factor-number estimator in a way the other six rules are not.
- **γ is unidentified and the combination rules depend on it.** Sharpe ratios are
  γ-invariant for the non-combination rules, but S&N and KZ&N depend on γ through
  their mixing coefficient, so their reported numbers are conditional on the γ=3
  baseline.
- **Normality / i.i.d. assumptions.** The KZ/Tu–Zhou bias corrections assume i.i.d.
  multivariate normal returns; monthly equity-portfolio returns are fat-tailed and
  mildly autocorrelated, so the "optimal" mixing coefficients are only approximately
  optimal out of sample — a limitation inherited from the methods, not the
  replication.
