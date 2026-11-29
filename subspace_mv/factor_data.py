"""Calibrate the three-factor distribution from Kenneth French monthly factor data.

Chen & Yuan (2016), Section 3.1, follow Tu & Zhou (2011): the three factors
(Mkt-RF, SMB, HML) are drawn from a multivariate normal whose mean vector and
covariance matrix are calibrated from monthly data over July 1963 - August 2007
(inclusive). Data source: Kenneth French Data Library,
http://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
(file F-F_Research_Data_Factors_CSV.zip).

Units convention (see REPLICATION.md): French publishes factors in *percent* per
month. We keep that percent convention throughout the simulation so that the
residual variances Uniform(0.10, 0.30) and the "~20% volatility" statement in the
paper are interpreted consistently. All moments stored here are in percent.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

FF_FACTORS_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_CSV.zip"
)

# Paper's calibration window (inclusive), YYYYMM integers as used by French CSVs.
CALIB_START = 196307
CALIB_END = 200708

# Factor order used everywhere downstream: market, size, value.
FACTOR_NAMES = ("Mkt-RF", "SMB", "HML")


@dataclass
class FactorCalibration:
    """Calibrated multivariate-normal parameters for the three factors (percent units)."""

    mean: np.ndarray  # shape (3,)
    cov: np.ndarray  # shape (3, 3)
    factor_names: tuple[str, ...]
    start: int
    end: int
    n_months: int
    source_url: str

    def to_json(self, path: str | Path) -> None:
        payload = asdict(self)
        payload["mean"] = self.mean.tolist()
        payload["cov"] = self.cov.tolist()
        payload["factor_names"] = list(self.factor_names)
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "FactorCalibration":
        payload = json.loads(Path(path).read_text())
        return cls(
            mean=np.asarray(payload["mean"], dtype=float),
            cov=np.asarray(payload["cov"], dtype=float),
            factor_names=tuple(payload["factor_names"]),
            start=payload["start"],
            end=payload["end"],
            n_months=payload["n_months"],
            source_url=payload["source_url"],
        )


def _download_ff_zip(url: str = FF_FACTORS_URL) -> bytes:
    """Download the French factors zip archive."""
    with urlopen(url, timeout=60) as resp:  # noqa: S310 (official, fixed URL)
        return resp.read()


def parse_ff_factors_csv(raw_csv: str) -> pd.DataFrame:
    """Parse the monthly block of the French factors CSV into a tidy DataFrame.

    The CSV has a header blurb, then a monthly block keyed by YYYYMM, then an
    annual block. We keep only rows whose index is a 6-digit YYYYMM integer.
    """
    lines = raw_csv.splitlines()
    # Locate the first data line: a comma-separated row starting with 6 digits.
    start_idx = next(
        i
        for i, ln in enumerate(lines)
        if "," in ln and ln.split(",")[0].strip()[:6].isdigit()
        and len(ln.split(",")[0].strip()) == 6
    )
    rows = []
    for ln in lines[start_idx:]:
        key = ln.split(",")[0].strip()
        if not (key.isdigit() and len(key) == 6):
            break  # reached the annual block / footer
        parts = [p.strip() for p in ln.split(",")]
        rows.append([int(parts[0])] + [float(x) for x in parts[1:4]])
    df = pd.DataFrame(rows, columns=["date", *FACTOR_NAMES]).set_index("date")
    return df


def calibrate_factors(
    start: int = CALIB_START,
    end: int = CALIB_END,
    url: str = FF_FACTORS_URL,
    raw_csv: str | None = None,
) -> FactorCalibration:
    """Download (or accept) the French factors and calibrate mean/cov over [start, end].

    Pass ``raw_csv`` to calibrate from a local copy without network access.
    """
    if raw_csv is None:
        zip_bytes = _download_ff_zip(url)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            raw_csv = zf.read(name).decode("latin-1")

    df = parse_ff_factors_csv(raw_csv)
    window = df.loc[(df.index >= start) & (df.index <= end)]
    if window.empty:
        raise ValueError(f"No factor rows in window [{start}, {end}].")

    mean = window.mean().to_numpy(dtype=float)
    # ddof=1 sample covariance, consistent with the paper's convention.
    cov = window.cov(ddof=1).to_numpy(dtype=float)
    return FactorCalibration(
        mean=mean,
        cov=cov,
        factor_names=FACTOR_NAMES,
        start=start,
        end=end,
        n_months=int(window.shape[0]),
        source_url=url,
    )


def load_calibration(path: str | Path) -> FactorCalibration:
    """Load a previously saved calibration JSON."""
    return FactorCalibration.from_json(path)
