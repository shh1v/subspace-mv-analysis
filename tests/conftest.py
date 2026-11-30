"""Shared fixtures. Prefer a cached calibration JSON; fall back to a synthetic one.

Tests should not require network access. If data/ff_calibration.json exists it is
used; otherwise a small deterministic stand-in calibration is provided so unit
tests still exercise the full pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from subspace_mv.factor_data import FACTOR_NAMES, FactorCalibration, load_calibration
from subspace_mv.empirical_data import load_processed

CALIB_PATH = Path(__file__).resolve().parents[1] / "data" / "ff_calibration.json"
EMPIRICAL_DIR = Path(__file__).resolve().parents[1] / "data" / "empirical"


@pytest.fixture(scope="session")
def calibration() -> FactorCalibration:
    """Calibrated FF factors if available, else a representative synthetic set."""
    if CALIB_PATH.exists():
        return load_calibration(CALIB_PATH)
    # Synthetic fallback mirroring the real FF monthly moments (percent units).
    mean = np.array([0.48, 0.22, 0.45])
    cov = np.array(
        [[19.15, 4.01, -4.71],
         [4.01, 10.21, -2.27],
         [-4.71, -2.27, 7.71]]
    )
    return FactorCalibration(
        mean=mean, cov=cov, factor_names=FACTOR_NAMES,
        start=196307, end=200708, n_months=530, source_url="synthetic",
    )


@pytest.fixture(scope="session")
def empirical_dataset():
    """Processed Section 3.2 dataset (decimal excess returns), or skip if absent.

    Run ``python -m scripts.download_data --out data/empirical`` to populate it.
    """
    if not (EMPIRICAL_DIR / "processed" / "excess_25.csv").exists():
        pytest.skip(
            "Processed empirical data not found. Run "
            "`python -m scripts.download_data --out data/empirical` first."
        )
    return load_processed(EMPIRICAL_DIR)
