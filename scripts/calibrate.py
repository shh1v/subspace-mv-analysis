"""CLI: download Kenneth French factors and save the calibrated distribution.

Usage:
    python scripts/calibrate.py --out data/ff_calibration.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from subspace_mv.factor_data import CALIB_END, CALIB_START, calibrate_factors


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate FF three-factor distribution.")
    p.add_argument("--out", default="data/ff_calibration.json", help="output JSON path")
    p.add_argument("--start", type=int, default=CALIB_START, help="YYYYMM inclusive start")
    p.add_argument("--end", type=int, default=CALIB_END, help="YYYYMM inclusive end")
    args = p.parse_args()

    calib = calibrate_factors(start=args.start, end=args.end)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    calib.to_json(out)

    print(f"Calibrated {calib.n_months} months [{calib.start}, {calib.end}] -> {out}")
    print("factor means (percent):", calib.mean)
    print("factor vols  (percent):", (calib.cov.diagonal() ** 0.5))


if __name__ == "__main__":
    main()
