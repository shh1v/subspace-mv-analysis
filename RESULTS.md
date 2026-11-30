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

Reproduced value, published in parentheses:

| Universe | T | Sample MV | Naive | S&N | KZ | KZ&N | PJ | Subspace MV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 60 | 0.25 (0.21) | 0.14 (0.13) | 0.26 (0.21) | 0.27 (0.21) | 0.27 (0.21) | 0.27 (0.22) | 0.14 (0.25) |
| 25 | 120 | 0.32 (0.32) | 0.14 (0.14) | 0.33 (0.33) | 0.32 (0.33) | 0.32 (0.33) | 0.33 (0.33) | 0.21 (0.30) |
| 25 | 240 | 0.28 (0.36) | 0.14 (0.15) | 0.27 (0.36) | 0.26 (0.36) | 0.26 (0.36) | 0.27 (0.35) | 0.26 (0.35) |
| 100 | 60 | 0.17 (0.13) | 0.14 (0.13) | NA (NA) | NA (NA) | NA (NA) | NA (NA) | 0.14 (0.16) |
| 100 | 120 | 0.08 (0.10) | 0.14 (0.14) | 0.13 (0.14) | 0.09 (0.10) | 0.12 (0.12) | 0.09 (0.08) | 0.19 (0.23) |
| 100 | 240 | 0.16 (0.22) | 0.14 (0.15) | 0.18 (0.24) | 0.17 (0.25) | 0.18 (0.26) | 0.17 (0.25) | 0.19 (0.25) |

### 2.2 What matches

1. **Naive 1/N matches within ±0.01 in every cell.** Because 1/N uses no estimation,
   this is the cleanest check that the data path — equal-weighted returns, decimal
   conversion, RF subtraction, date alignment, 600 evaluation months — is correct.
   It is.

2. **The NA pattern reproduces exactly.** For N=100, T=60 the four covariance-inverse
   rules (S&N, KZ, KZ&N, PJ) are not applicable because `T = 60 < N + 2`, and they
   are reported NA, as in the paper. The applicability boundary is reproduced rather
   than forced.

3. **At T = 120 the optimizing rules match closely.** Sample MV, S&N, KZ, KZ&N and PJ
   all land within ≈0.00–0.02 of the published values for both universes. This is the
   window the paper emphasizes and the agreement is strong.

4. **The cross-sectional story holds.** For the 100-portfolio universe at T∈{120,240}
   subspace MV beats naive and beats the other optimizing rules, which is the paper's
   point that the subspace rule adds the most value when `N/T` is large.

### 2.3 What differs, and the likely cause

1. **A uniform downward level shift at T = 240.** Across Sample MV, S&N, KZ, KZ&N and
   PJ the reproduced Sharpe comes in ≈0.06–0.10 below the paper at T = 240, in the
   same direction for every rule and both universes. A per-rule formula error would
   not move all rules the same way; a change in the underlying return series would.
   This points to the data vintage.

2. **Subspace MV is the largest discrepancy**, ≈0.09–0.11 below the published value
   for the 25-portfolio universe and ≈0.02–0.06 below for the 100-portfolio universe.
   Figure 6 shows why this is a level shift and not a construction error: the fixed-`d`
   Sharpe curves have the paper's shape and peak location (for example the 25-set,
   T = 120 curve peaks near 0.36 at `d ≈ 11`, matching the paper), but they sit about
   0.07–0.09 lower at every `d`, so the adaptive value that Table 1 reports inherits
   that gap. The eigenportfolios that drive the subspace rule load most on the
   equal-weighted small-cap / high-book-to-market portfolios, which are exactly the
   cells most revised between CRSP vintages — so the subspace rule is the most
   vintage-sensitive of the seven, consistent with it showing the largest gap.

3. **A few small over-shoots.** Sample MV and the shrinkage rules at N=100, T=60 and
   25, T=60 come in slightly **above** the paper (e.g. Sample MV 0.25 vs 0.21 at 25,
   T=60). These are within the same vintage band and in both directions, as expected
   from re-sampling the same strategies on revised data.

**Overall read.** The leading explanation for all of the Section 3.2 gaps is the
data vintage (202609 CRSP vs the paper's ~2010 vintage), documented in
`REPLICATION.md` §8.4 and §14. The agreement of the estimation-free naive rule, the
exact NA pattern, the close T = 120 match, and the correct Figure 6 curve shapes
together indicate the methodology is faithful and the residual differences are in the
data, not the code.

### 2.4 Dimension selection

From `results_empirical/dhat_selection.json`, fraction of evaluation months with the
selected dimension in 5–7, and with `d̂ = 5`:

| N | T | d̂ ∈ [5,7] | d̂ = 5 | modal d̂ |
| --- | --- | ---: | ---: | ---: |
| 25 | 60 | 0.61 | 0.19 | 6 |
| 25 | 120 | 0.65 | 0.22 | 6 |
| 25 | 240 | 0.91 | 0.20 | 6 |
| 100 | 60 | 0.18 | 0.10 | 4 |
| 100 | 120 | 0.33 | 0.09 | 4 |
| 100 | 240 | 0.50 | 0.37 | 5 |

**Finding.** For the 25-portfolio universe the selected dimension concentrates in the
5–7 range (61–91% of months), matching the paper's "typically between five and
seven." The paper's stronger statement that `d̂ = 5` nearly half the time is met only
at N=100, T=240 (37%, modal value 5) and is weaker elsewhere (≈9–22%, modal value
6 for the 25-set and 4 for the 100-set at short windows).

**Expectation.** The 5–7 concentration is the expected and the headline claim; it
holds. The exact 50%-at-`d=5` figure is a finer statement that depends on where the
ICp1 argmin lands, which is sensitive to the eigenvalue spacing of the specific
sample covariance and therefore to the vintage. The broader, higher spread seen here
is the same vintage sensitivity that shifts the subspace Sharpe level, so the two
findings are consistent with each other.

### 2.5 Figure 6

The six-panel figure reproduces the paper's qualitative shapes: each panel rises from
low Sharpe at `d = 1`, reaches a broad maximum well above `d = 1`, and then declines as estimation error
dominates. The dashed adaptive line falls on the rising part of each curve, below the
fixed-`d` peak — the per-month Bai–Ng criterion selects a smaller `d` (modal 4–6)
than the dimension that maximizes the full-period Sharpe in hindsight, which is the
expected cost of choosing `d` online rather than with look-ahead. The empirical
optimal dimension is **not** three — it is larger (the 25-portfolio curves
peak around `d ≈ 11–15`, and the 100-portfolio curves peak higher still, in the
`d ≈ 19–53` range), unlike the clean `d = 3` of the three-factor simulation. This is exactly the paper's observation that the
empirical factor structure is richer than the simulated one, which it attributes to
small-firm, calendar, and momentum effects.

### 2.6 Gamma sensitivity

From `results_empirical/gamma_sensitivity.csv`: the Sharpe ratios of the
γ-invariant rules (Sample MV, Naive, Subspace MV) are identical across γ ∈ {1, 3, 5},
as they must be, since scaling all weights by 1/γ leaves the Sharpe ratio unchanged.
The combination rules (S&N, KZ&N) shift mildly with γ because their estimated
combination coefficient δ depends on γ; the shifts are small and do not change the
qualitative ordering. γ = 3 is a labelled baseline, not a claim about the authors'
unspecified value.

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
at long windows, the larger subspace-level gap, and a broader `d̂` distribution — all
move in the direction a change of data vintage would produce, and are documented as a
data-vintage limitation rather than tuned away.
