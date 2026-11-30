"""Fama-French data acquisition for Chen & Yuan (2016) Section 3.2 empirical study.

Datasets (Kenneth French Data Library,
http://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):

- 25 portfolios  : 5x5 formed on size (ME) and book-to-market (BEME).
- 100 portfolios : 10x10 formed on size and book-to-market.
- Risk-free rate : the RF column of F-F_Research_Data_Factors.

Chen & Yuan explicitly use the EQUAL-WEIGHTED monthly returns (not value-weighted).
We parse the "Average Equal Weighted Returns -- Monthly" block of each portfolio
file. Returns and RF are published in PERCENT; we convert to decimals, then form
excess returns by subtracting RF from each portfolio.

Evaluation window January 1961 - December 2010 needs a historical lookback. The
longest estimation window is 240 months, so we retain data from January 1941
onward (1961-01 minus 240 months = 1941-01). Raw downloads and processed arrays
are saved separately with a provenance record (source URLs, download date, data
vintage, SHA-256 checksums).

Data-vintage note. The French library is updated continuously; the archive served
today reflects the current CRSP vintage (recorded in the provenance file), not the
2010-era vintage Chen & Yuan used. Returns through 2010 can be revised retroactively
(delisting, restatement), so small numerical differences from the paper are
expected and documented. We clip the evaluation sample at 2010-12 regardless of how
far the live file extends, so no post-2010 observation enters the evaluation.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
URL_25 = BASE_URL + "25_Portfolios_5x5_CSV.zip"
URL_100 = BASE_URL + "100_Portfolios_10x10_CSV.zip"
URL_FACTORS = BASE_URL + "F-F_Research_Data_Factors_CSV.zip"

EW_MARKER = "Average Equal Weighted Returns -- Monthly"
VW_MARKER = "Average Value Weighted Returns -- Monthly"

# Evaluation period (inclusive), YYYYMM integers as used by French CSVs.
EVAL_START = 196101
EVAL_END = 201012
N_EVAL_MONTHS = 600  # Jan 1961 - Dec 2010

# Historical lookback floor: 1961-01 minus the longest (240-month) window.
HIST_START = 194101
MAX_WINDOW = 240

MISSING_SENTINELS = (-99.99, -999.0)


# --------------------------------------------------------------------------- #
# Low-level download / parse
# --------------------------------------------------------------------------- #
def _download(url: str) -> bytes:
    """Download raw bytes from an official, fixed French-library URL."""
    with urlopen(url, timeout=120) as resp:  # noqa: S310 (fixed official URL)
        return resp.read()


def _csv_from_zip(zip_bytes: bytes) -> str:
    """Extract the single CSV member from a French zip archive (latin-1)."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        return zf.read(name).decode("latin-1")


def parse_monthly_block(raw_csv: str, marker: str) -> pd.DataFrame:
    """Parse one monthly block of a French portfolio CSV into a DataFrame.

    The block begins at ``marker`` (e.g. the equal-weighted monthly header),
    followed by a column-name row, then monthly rows keyed by 6-digit YYYYMM.
    Parsing stops at the first non-YYYYMM row (the next block / annual section).
    Missing sentinels (-99.99, -999) become NaN.
    """
    lines = raw_csv.splitlines()
    start = next(i for i, ln in enumerate(lines) if marker in ln)
    header = [c.strip() for c in lines[start + 1].split(",")]
    col_names = header[1:]  # first header cell is the (blank) date column
    records: dict[int, list[float]] = {}
    for ln in lines[start + 2:]:
        cells = ln.split(",")
        key = cells[0].strip()
        if key.isdigit() and len(key) == 6:
            vals = [float(x) for x in cells[1 : 1 + len(col_names)]]
            records[int(key)] = vals
        elif records:
            break  # reached the next block
    df = pd.DataFrame.from_dict(records, orient="index", columns=col_names)
    df.index.name = "date"
    df = df.sort_index()
    for s in MISSING_SENTINELS:
        df = df.mask(np.isclose(df, s))
    return df


def parse_rf(raw_csv: str) -> pd.Series:
    """Parse the monthly RF column from the F-F factors CSV (percent units)."""
    lines = raw_csv.splitlines()
    start = next(
        i
        for i, ln in enumerate(lines)
        if "," in ln
        and ln.split(",")[0].strip().isdigit()
        and len(ln.split(",")[0].strip()) == 6
    )
    records: dict[int, float] = {}
    for ln in lines[start:]:
        cells = [c.strip() for c in ln.split(",")]
        key = cells[0]
        if key.isdigit() and len(key) == 6:
            records[int(key)] = float(cells[4])  # column order: Mkt-RF,SMB,HML,RF
        elif records:
            break
    rf = pd.Series(records, name="RF").sort_index()
    rf.index.name = "date"
    return rf


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
@dataclass
class DataProvenance:
    """Source URLs, download timestamp, data vintage, and raw-file checksums."""

    source_urls: dict[str, str]
    download_date_utc: str
    data_vintage: str  # e.g. "202609 CRSP database" extracted from the file header
    sha256: dict[str, str]

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "DataProvenance":
        return cls(**json.loads(Path(path).read_text()))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_vintage(raw_csv: str) -> str:
    """Pull the 'created using the YYYYMM CRSP database' line if present."""
    for ln in raw_csv.splitlines()[:5]:
        if "CRSP database" in ln:
            return ln.strip()
    return "unknown"


# --------------------------------------------------------------------------- #
# High-level acquisition and processing
# --------------------------------------------------------------------------- #
@dataclass
class EmpiricalDataset:
    """Processed decimal excess returns plus raw (percent) returns and RF.

    excess_25 / excess_100 : (n_months, N) decimal excess returns, DataFrames
        indexed by YYYYMM, from HIST_START through EVAL_END.
    rf       : decimal risk-free rate over the same index.
    raw_25 / raw_100 : decimal RAW (non-excess) portfolio returns over the index.
    """

    excess_25: pd.DataFrame
    excess_100: pd.DataFrame
    raw_25: pd.DataFrame
    raw_100: pd.DataFrame
    rf: pd.Series


def _align_and_build(
    ew: pd.DataFrame, rf: pd.Series, start: int, end: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clip to [start, end], convert percent->decimal, subtract RF to get excess."""
    ew = ew.loc[(ew.index >= start) & (ew.index <= end)]
    rf_w = rf.loc[(rf.index >= start) & (rf.index <= end)]
    # Align on the common monthly index.
    idx = ew.index.intersection(rf_w.index)
    ew = ew.loc[idx]
    rf_w = rf_w.loc[idx]
    raw_dec = ew / 100.0  # percent -> decimal
    rf_dec = rf_w / 100.0
    excess = raw_dec.sub(rf_dec, axis=0)  # excess = portfolio return - RF
    return raw_dec, excess


def build_dataset(
    raw_25: str | None = None,
    raw_100: str | None = None,
    raw_factors: str | None = None,
    start: int = HIST_START,
    end: int = EVAL_END,
) -> tuple[EmpiricalDataset, DataProvenance]:
    """Download (or accept) and process the three source files into decimals.

    Pass the raw CSV strings to build offline (e.g. from a saved raw copy);
    otherwise the three archives are downloaded from the French library.
    """
    urls = {"25": URL_25, "100": URL_100, "factors": URL_FACTORS}
    checksums: dict[str, str] = {}

    if raw_25 is None:
        b = _download(URL_25)
        checksums["25"] = _sha256(b)
        raw_25 = _csv_from_zip(b)
    if raw_100 is None:
        b = _download(URL_100)
        checksums["100"] = _sha256(b)
        raw_100 = _csv_from_zip(b)
    if raw_factors is None:
        b = _download(URL_FACTORS)
        checksums["factors"] = _sha256(b)
        raw_factors = _csv_from_zip(b)

    ew25 = parse_monthly_block(raw_25, EW_MARKER)
    ew100 = parse_monthly_block(raw_100, EW_MARKER)
    rf = parse_rf(raw_factors)

    raw25_dec, exc25 = _align_and_build(ew25, rf, start, end)
    raw100_dec, exc100 = _align_and_build(ew100, rf, start, end)
    rf_dec = (rf.loc[(rf.index >= start) & (rf.index <= end)] / 100.0)

    dataset = EmpiricalDataset(
        excess_25=exc25,
        excess_100=exc100,
        raw_25=raw25_dec,
        raw_100=raw100_dec,
        rf=rf_dec.loc[exc25.index],
    )
    provenance = DataProvenance(
        source_urls=urls,
        download_date_utc=datetime.now(timezone.utc).isoformat(),
        data_vintage=_extract_vintage(raw_25),
        sha256=checksums,
    )
    return dataset, provenance


# --------------------------------------------------------------------------- #
# Persistence (raw + processed, saved separately)
# --------------------------------------------------------------------------- #
def download_and_save(out_dir: str | Path) -> DataProvenance:
    """Download the three archives, save RAW csvs and PROCESSED parquet/csv.

    Layout under out_dir:
        raw/25_portfolios.csv, raw/100_portfolios.csv, raw/ff_factors.csv
        processed/excess_25.csv, processed/excess_100.csv,
        processed/raw_25.csv, processed/raw_100.csv, processed/rf.csv
        provenance.json
    """
    out = Path(out_dir)
    raw_dir = out / "raw"
    proc_dir = out / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    checksums: dict[str, str] = {}
    raws: dict[str, str] = {}
    for key, url, fname in [
        ("25", URL_25, "25_portfolios.csv"),
        ("100", URL_100, "100_portfolios.csv"),
        ("factors", URL_FACTORS, "ff_factors.csv"),
    ]:
        b = _download(url)
        checksums[key] = _sha256(b)
        csv_text = _csv_from_zip(b)
        (raw_dir / fname).write_text(csv_text, encoding="utf-8")
        raws[key] = csv_text

    dataset, _ = build_dataset(raws["25"], raws["100"], raws["factors"])
    dataset.excess_25.to_csv(proc_dir / "excess_25.csv")
    dataset.excess_100.to_csv(proc_dir / "excess_100.csv")
    dataset.raw_25.to_csv(proc_dir / "raw_25.csv")
    dataset.raw_100.to_csv(proc_dir / "raw_100.csv")
    dataset.rf.to_csv(proc_dir / "rf.csv")

    provenance = DataProvenance(
        source_urls={"25": URL_25, "100": URL_100, "factors": URL_FACTORS},
        download_date_utc=datetime.now(timezone.utc).isoformat(),
        data_vintage=_extract_vintage(raws["25"]),
        sha256=checksums,
    )
    provenance.to_json(out / "provenance.json")
    return provenance


def load_processed(out_dir: str | Path) -> EmpiricalDataset:
    """Load previously saved processed decimal excess returns and RF."""
    proc = Path(out_dir) / "processed"
    read = lambda f: pd.read_csv(proc / f, index_col="date")
    rf = pd.read_csv(proc / "rf.csv", index_col="date")["RF"]
    return EmpiricalDataset(
        excess_25=read("excess_25.csv"),
        excess_100=read("excess_100.csv"),
        raw_25=read("raw_25.csv"),
        raw_100=read("raw_100.csv"),
        rf=rf,
    )
