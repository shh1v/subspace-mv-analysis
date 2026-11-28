"""Tests for French factor CSV parsing and calibration (offline, synthetic CSV)."""

from __future__ import annotations

import numpy as np

from subspace_mv.factor_data import FACTOR_NAMES, calibrate_factors, parse_ff_factors_csv

# Minimal CSV mimicking the French monthly block, with header blurb and annual tail.
SAMPLE_CSV = """This file was created ... Research Data Factors

,Mkt-RF,SMB,HML,RF
196307,-0.39,-0.47,-0.83,0.27
196308,5.07,-0.79,1.67,0.25
196309,-1.57,-0.48,0.18,0.27
200707,-3.73,0.78,-3.52,0.40
200708,0.75,0.25,-2.26,0.42

 Annual Factors: January-December
1964,16.00,-4.00,8.00,3.00
"""


def test_parse_keeps_monthly_block_only():
    df = parse_ff_factors_csv(SAMPLE_CSV)
    assert list(df.columns) == list(FACTOR_NAMES)
    assert df.index.min() == 196307
    assert df.index.max() == 200708
    assert 1964 not in df.index  # annual block excluded
    assert df.shape == (5, 3)


def test_calibrate_from_local_csv_window():
    calib = calibrate_factors(start=196307, end=196309, raw_csv=SAMPLE_CSV)
    assert calib.n_months == 3
    expected_mean = np.array([(-0.39 + 5.07 - 1.57) / 3,
                              (-0.47 - 0.79 - 0.48) / 3,
                              (-0.83 + 1.67 + 0.18) / 3])
    np.testing.assert_allclose(calib.mean, expected_mean, rtol=1e-9)
    # Covariance uses ddof=1.
    block = np.array([[-0.39, -0.47, -0.83], [5.07, -0.79, 1.67], [-1.57, -0.48, 0.18]])
    np.testing.assert_allclose(calib.cov, np.cov(block, rowvar=False, ddof=1), rtol=1e-9)
