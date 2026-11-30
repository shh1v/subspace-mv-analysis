"""CLI: download and preprocess the Fama-French datasets for Section 3.2.

Downloads the 25 (5x5) and 100 (10x10) equal-weighted portfolios and the RF
series, converts to decimal excess returns, and saves raw + processed files plus
a provenance record (source URLs, download date, data vintage, SHA-256 checksums).

    python scripts/download_data.py --out data/empirical
"""

from __future__ import annotations

import argparse

from subspace_mv.empirical_data import download_and_save


def main() -> None:
    p = argparse.ArgumentParser(description="Download Fama-French Section 3.2 datasets.")
    p.add_argument("--out", default="data/empirical", help="output directory")
    args = p.parse_args()

    prov = download_and_save(args.out)
    print(f"Saved raw + processed data under {args.out}")
    print(f"  data vintage : {prov.data_vintage}")
    print(f"  download (UTC): {prov.download_date_utc}")
    print("  SHA-256:")
    for k, v in prov.sha256.items():
        print(f"    {k}: {v}")


if __name__ == "__main__":
    main()
