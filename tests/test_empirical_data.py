"""Data-integrity tests for the Section 3.2 Fama-French datasets.

These exercise the parser on small synthetic CSV fragments (no network), plus
structural checks on the saved processed dataset when it is present.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from subspace_mv.empirical_data import (
    EVAL_END,
    EVAL_START,
    HIST_START,
    N_EVAL_MONTHS,
    build_dataset,
    parse_monthly_block,
    parse_rf,
)

# --------------------------------------------------------------------------- #
# Synthetic CSV fragments mirroring the French file layout.
# --------------------------------------------------------------------------- #
PORTFOLIO_CSV = """This file was created using the 999912 CRSP database.
It contains value- and equal-weighted returns.

  Average Value Weighted Returns -- Monthly
,A,B
194012, 1.00, 2.00
194101, 3.00, 4.00

  Average Equal Weighted Returns -- Monthly
,A,B
194012, 5.00, 6.00
194101, 7.00, -99.99
194102, 9.00, 10.00

  Average Value Weighted Returns -- Annual
,A,B
1940, 11.00, 12.00
"""

FACTORS_CSV = """This file was created using the 999912 CRSP database.

,Mkt-RF,SMB,HML,RF
194012,  1.11,  0.50, -0.30,  0.01
194101,  2.22, -0.40,  0.60,  0.02
194102,  3.33,  0.10,  0.20,  0.03

  Annual Factors: January-December
1940,  5.00,  1.00,  1.00,  0.20
"""


def test_parse_equal_weighted_block_not_value_weighted():
    """Parser selects the EQUAL-weighted block, not the value-weighted one."""
    ew = parse_monthly_block(PORTFOLIO_CSV, "Average Equal Weighted Returns -- Monthly")
    # EW block starts at 194012 with values 5,6 (VW would be 1,2).
    assert ew.loc[194012, "A"] == 5.0
    assert ew.loc[194012, "B"] == 6.0
    # Stops before the annual block (no 1940 row as a monthly key).
    assert 1940 not in ew.index


def test_missing_sentinel_becomes_nan():
    ew = parse_monthly_block(PORTFOLIO_CSV, "Average Equal Weighted Returns -- Monthly")
    assert np.isnan(ew.loc[194101, "B"])  # -99.99 sentinel -> NaN
    assert ew.loc[194101, "A"] == 7.0


def test_parse_rf_column():
    rf = parse_rf(FACTORS_CSV)
    assert rf.loc[194012] == 0.01
    assert rf.loc[194101] == 0.02
    assert 1940 not in rf.index  # annual block excluded


def test_build_dataset_from_raw_strings_decimals_and_excess():
    """Percent->decimal conversion and excess = portfolio - RF, offline."""
    ds, prov = build_dataset(
        raw_25=PORTFOLIO_CSV,
        raw_100=PORTFOLIO_CSV,
        raw_factors=FACTORS_CSV,
        start=194012,
        end=194102,
    )
    # Common aligned months are 194012, 194101, 194102.
    # 194012: portfolio A = 5% -> 0.05 decimal; RF = 0.01% -> 0.0001; excess = 0.0499.
    assert ds.raw_25.loc[194012, "A"] == pytest.approx(0.05)
    assert ds.rf.loc[194012] == pytest.approx(0.0001)
    assert ds.excess_25.loc[194012, "A"] == pytest.approx(0.05 - 0.0001)
    # Vintage captured from the header.
    assert "999912" in prov.data_vintage


# --------------------------------------------------------------------------- #
# Structural checks on the real saved dataset (skipped if not downloaded).
# --------------------------------------------------------------------------- #
def test_real_dataset_shapes_and_eval_window(empirical_dataset):
    ds = empirical_dataset
    assert ds.excess_25.shape[1] == 25
    assert ds.excess_100.shape[1] == 100
    # Index spans the historical lookback through the evaluation end.
    assert ds.excess_25.index.min() <= HIST_START
    assert ds.excess_25.index.max() == EVAL_END
    # The Jan 1961 - Dec 2010 block is exactly 600 months (N_EVAL_MONTHS). The
    # rolling estimation window is drawn from WITHIN this block, so the number of
    # investable months per run is 600 - T (see test_empirical_rolling.py).
    block = ds.excess_25.loc[(ds.excess_25.index >= EVAL_START) & (ds.excess_25.index <= EVAL_END)]
    assert block.shape[0] == N_EVAL_MONTHS == 600


def test_real_dataset_no_post_2010_in_eval(empirical_dataset):
    """No observation beyond Dec 2010 enters the evaluation sample."""
    ds = empirical_dataset
    assert ds.excess_25.index.max() <= EVAL_END
    assert ds.excess_100.index.max() <= EVAL_END


def test_real_dataset_decimal_scale(empirical_dataset):
    """Returns are decimals (monthly), not percent: |excess| well under 2 typically."""
    ds = empirical_dataset
    # A decimal monthly return rarely exceeds ~1.0 in magnitude; percent would be ~100.
    assert np.nanmax(np.abs(ds.excess_25.to_numpy())) < 2.0
    assert np.nanmax(np.abs(ds.excess_100.to_numpy())) < 2.0


def test_real_dataset_25_has_lookback_for_240(empirical_dataset):
    """At least 240 months of history precede Jan 1961 for the longest window."""
    ds = empirical_dataset
    before_1961 = ds.excess_25.loc[ds.excess_25.index < EVAL_START]
    assert before_1961.shape[0] >= 240


def test_real_25_portfolios_complete(empirical_dataset):
    """The 25-portfolio set has no missing observations over the retained period."""
    ds = empirical_dataset
    assert int(ds.excess_25.isna().sum().sum()) == 0
