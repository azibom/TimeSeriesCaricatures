"""Discover actual SOL subsequences that repeat more often than in its peers."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sol_caricature import ASSETS, START, END, fetch


def windows(returns, year, length):
    data = returns.loc[str(year)]
    count = len(data) // length
    paths = data.iloc[:count * length].to_numpy().reshape(count, length, len(ASSETS))
    return np.cumsum(paths, axis=1).transpose(0, 2, 1)


def distances(paths, template):
    return np.sqrt(np.mean((paths - template) ** 2, axis=-1))


def discover(train):
    candidates = []
    for index, template in enumerate(train[:, 0]):
        distance = distances(train, template)
        threshold = np.quantile(distance[:, 1:], 0.20)
        matches = distance <= threshold
        usable = np.arange(len(train)) != index
        excess = matches[:, 0] - matches[:, 1:].mean(axis=1)
        halves = np.array_split(np.arange(len(train)), 2)
        gaps = [excess[half[usable[half]]].mean() for half in halves]
        count = int(matches[usable, 0].sum())
        if count >= 3:
            candidates.append((min(gaps), excess[usable].mean(), index, threshold, count))
    return max(candidates, default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Cached daily prices with a date column")
    parser.add_argument("--output", type=Path, default=Path("artifacts/sol-motifs"))
    args = parser.parse_args()
    prices = (pd.read_csv(args.csv, index_col="date") if args.csv else
              pd.concat([fetch(asset) for asset in ASSETS], axis=1))
    dates = pd.date_range(str(START), str(END), inclusive="left", freq="D")
    prices.index = pd.to_datetime(prices.index)
    prices = prices.reindex(dates)[ASSETS]
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError("Expected complete, positive daily prices for 2024–2025.")
    returns = np.log(prices).diff().dropna()
    args.output.mkdir(parents=True, exist_ok=True)
    prices.to_csv(args.output / "prices.csv", index_label="date")

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, length in zip(axes, (5, 20)):
        train = windows(returns, 2024, length)
        test = windows(returns, 2025, length)
        choice = discover(train)
        if choice is None:
            rows.append({"days": length, "status": "no_candidate_with_three_matches"})
            ax.set_title(f"{length} days | no qualifying candidate")
            continue
        worst_gap, train_gap, index, threshold, train_hits = choice
        template = train[index, 0]
        matches = distances(test, template) <= threshold
        train_dates = returns.loc["2024"].index
        test_dates = returns.loc["2025"].index
        hits = np.flatnonzero(matches[:, 0])
        rows.append({
            "days": length, "template_start_utc": train_dates[index * length].date(),
            "train_other_sol_hits": train_hits, "train_windows_excluding_template": len(train) - 1,
            "train_gap": train_gap, "train_worst_half_gap": worst_gap, "threshold_log_rmse": threshold,
            "test_sol_hits": len(hits), "test_sol_windows": len(test),
            "test_peer_hits": int(matches[:, 1:].sum()), "test_peer_windows": matches[:, 1:].size,
            "test_gap": matches[:, 0].mean() - matches[:, 1:].mean(),
            "test_peer_rates": " | ".join(f"{asset}: {rate:.3f}" for asset, rate in
                                          zip(ASSETS[1:], matches[:, 1:].mean(axis=0))),
            "test_sol_match_dates": " | ".join(str(test_dates[i * length].date()) for i in hits),
            "template_daily_cumulative_percent": " | ".join(f"{v:.2f}" for v in np.expm1(template) * 100),
        })
        for i in hits:
            ax.plot(np.arange(length + 1), np.expm1(np.r_[0, test[i, 0]]) * 100,
                    color="#a591dc", alpha=0.36)
        ax.plot(np.arange(length + 1), np.expm1(np.r_[0, template]) * 100,
                color="#5422a9", linewidth=2.5, label="SOL prototype from 2024")
        ax.axhline(0, color="gray", linewidth=0.7)
        ax.set(title=f"{length} days | {len(hits)} SOL matches in 2025",
               xlabel="Days", ylabel="Cumulative return (%)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output / "motifs.png", dpi=160)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
