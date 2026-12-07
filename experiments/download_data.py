"""Download the public inputs for the archived experiments."""
import argparse
from datetime import date
from pathlib import Path

import pandas as pd
import requests

import sol_caricature as crypto

DATA = Path("data")
BIKE_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"


def fetch_panel(filename, start, end, refresh):
    path = DATA / filename
    if path.exists() and not refresh:
        print(f"Using {path}")
        return
    crypto.START, crypto.END = start, end
    panel = pd.concat([crypto.fetch(asset) for asset in crypto.ASSETS], axis=1).sort_index()
    expected = pd.date_range(start, end, inclusive="left", freq="D")
    panel.index = pd.to_datetime(panel.index)
    if not panel.index.equals(expected) or panel.isna().any().any() or (panel <= 0).any().any():
        raise ValueError(f"{filename}: provider did not return a complete daily price panel")
    panel.to_csv(path, index_label="date")
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("crypto", "bike", "all"), default="crypto")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    if args.dataset in ("crypto", "all"):
        fetch_panel("crypto_2024_2025.csv", date(2024, 1, 1), date(2026, 1, 1), args.refresh)
        fetch_panel("crypto_2026.csv", date(2026, 1, 1), date(2026, 12, 7), args.refresh)
    if args.dataset in ("bike", "all"):
        path = DATA / "uci-bike.zip"
        if args.refresh or not path.exists():
            response = requests.get(BIKE_URL, timeout=45)
            response.raise_for_status()
            path.write_bytes(response.content)
        print(f"Ready: {path}")


if __name__ == "__main__":
    main()
