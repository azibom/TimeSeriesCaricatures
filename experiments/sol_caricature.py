import argparse
from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

ASSETS = ["SOL", "ETH", "AVAX", "ADA", "NEAR"]
START, END = date(2024, 1, 1), date(2026, 1, 1)

def fetch(asset):
    closes = {}
    start = START
    while start < END:
        end = min(start + timedelta(days=200), END)
        response = requests.get(
            f"https://api.exchange.coinbase.com/products/{asset}-USD/candles",
            params={"granularity": 86400, "start": str(start), "end": str(end)},
            timeout=20,
        )
        response.raise_for_status()
        for timestamp, low, high, opening, close, volume in response.json():
            day = pd.to_datetime(timestamp, unit="s", utc=True).date()
            if start <= day < end:
                closes[day] = close
        start = end
    return pd.Series(closes, name=asset, dtype=float)

def analyze(prices, out, synthetic):
    expected = pd.date_range(str(START), str(END), inclusive="left", freq="D")
    prices.index = pd.to_datetime(prices.index)
    prices = prices.reindex(expected)[ASSETS]
    if prices.isna().any().any() or not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError("Missing or invalid daily closes. Supply a complete daily panel.")
    returns = np.log(prices).diff().dropna()
    rows = []
    for span in (5, 20):
        for year in (2024, 2025):
            yearly = returns.loc[str(year)]
            for offset in range(0, len(yearly) - span + 1, span):
                r = yearly.iloc[offset:offset + span]
                path = np.vstack([np.zeros(len(ASSETS)), r.cumsum().to_numpy()])
                peak = np.maximum.accumulate(path, axis=0)
                features = {
                    "absolute move": np.abs(path[-1]),
                    "positive jump": r.max().to_numpy(),
                    "negative jump": -r.min().to_numpy(),
                    "drawdown": (peak - path).max(axis=0),
                    "directional persistence": np.abs(path[-1]) / r.abs().sum().replace(0, np.nan).to_numpy(),
                }
                for name, values in features.items():
                    peer = np.median(values[1:])
                    gap = values[0] - peer
                    rows.append((year, span, r.index[0], name, values[0], peer, gap))
    windows = pd.DataFrame(rows, columns=["year", "days", "start", "feature", "sol", "peer_median", "gap"])
    summary = windows.groupby(["days", "feature", "year"]).gap.agg(
        windows="count", median_gap="median",
        sol_above_share=lambda x: (x > 0).sum() / x.count(),
    ).reset_index()
    out.mkdir(parents=True, exist_ok=True)
    windows.to_csv(out / "windows.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, span in zip(axes, (5, 20)):
        panel = summary[summary.days == span].pivot(index="feature", columns="year", values="sol_above_share")
        panel.mul(100).plot.barh(ax=ax)
        ax.axvline(50, color="gray", linestyle="--")
        ax.set(xlim=(0, 100), xlabel="Windows where SOL exceeds peer median (%)", title=f"{span}-day windows")
    fig.suptitle("Synthetic smoke test" if synthetic else "SOL vs ETH, AVAX, ADA, NEAR | 2024 vs 2025")
    fig.tight_layout()
    fig.savefig(out / "caricature.png", dpi=150)
    plt.close(fig)
    print(summary.to_string(index=False))

def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path, help="Daily close panel with date,SOL,ETH,AVAX,ADA,NEAR")
    source.add_argument("--smoke", action="store_true", help="Use synthetic data to verify the pipeline")
    args = parser.parse_args()
    if args.smoke:
        index = pd.date_range(str(START), str(END), inclusive="left", freq="D")
        rng = np.random.default_rng(42)
        increments = rng.normal(0, 0.02, (len(index), len(ASSETS)))
        increments[:, 0] *= 3
        prices = pd.DataFrame(np.exp(increments.cumsum(axis=0)), index=index, columns=ASSETS)
    elif args.csv:
        prices = pd.read_csv(args.csv, index_col="date")
    else:
        prices = pd.concat([fetch(asset) for asset in ASSETS], axis=1)
    analyze(prices, Path("artifacts/sol-smoke" if args.smoke else "artifacts/sol-caricature"), args.smoke)

if __name__ == "__main__":
    main()
