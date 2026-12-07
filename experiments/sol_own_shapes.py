"""Learn drawable, unlabeled SOL price-path templates and check their recurrence."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HISTORY = Path("data/crypto_2024_2025.csv")
RECENT = Path("data/crypto_2026.csv")


def make_windows(prices, length, start, end=None):
    returns = np.log(prices).diff().dropna().loc[start:end]
    count = len(returns) // length
    paths = returns.iloc[:count * length].to_numpy().reshape(count, length).cumsum(axis=1)
    scales = np.sqrt(np.mean(paths ** 2, axis=1))
    valid = scales > 1e-10
    dates = returns.index[::length][:count]
    return torch.tensor(paths[valid] / scales[valid, None], dtype=torch.float64), dates[valid]


def distances(windows, shapes):
    return (windows[:, None, :] - shapes[None, :, :]).square().mean(dim=-1)


def learn(windows, count=3):
    generator = torch.Generator()
    best = None
    for seed in range(8):
        generator.manual_seed(seed)
        shapes = torch.nn.Parameter(windows[torch.randperm(len(windows), generator=generator)[:count]].clone())
        optimizer = torch.optim.Adam([shapes], lr=0.03)
        for _ in range(160):
            optimizer.zero_grad()
            loss = distances(windows, shapes).min(dim=1).values.mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            cost, nearest = distances(windows, shapes).min(dim=1)
            if torch.bincount(nearest, minlength=count).min() >= 5:
                score = cost.mean().item()
                if best is None or score < best[0]:
                    best = score, shapes.detach().clone()
    if best is None:
        raise ValueError("No fit with at least five training windows per shape")
    return best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/sol-own-shapes"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    prices = pd.concat([pd.read_csv(p, index_col="date", usecols=["date", "SOL"])["SOL"]
                        for p in (HISTORY, RECENT)]).sort_index()
    prices.index = pd.to_datetime(prices.index)
    expected = pd.date_range("2024-01-01", "2026-12-06", freq="D")
    if not prices.index.equals(expected) or not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Expected complete positive daily SOL closes from 2024-01-01 to 2026-12-06")

    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex="row", sharey="row")
    report = []
    matches = []
    for row, length in enumerate((7, 20)):
        train, _ = make_windows(prices, length, "2024", "2025")
        test, dates = make_windows(prices, length, "2026")
        shapes = learn(train)
        train_cost, train_id = distances(train, shapes).min(dim=1)
        test_cost, test_id = distances(test, shapes).min(dim=1)
        for i, ax in enumerate(axes[row]):
            observed = train_cost[train_id == i]
            threshold = torch.quantile(observed, 0.80)
            indices = torch.where((test_id == i) & (test_cost <= threshold))[0]
            closest = indices[test_cost[indices].argsort()[:4]]
            for j in closest.tolist():
                ax.plot(np.arange(length + 1), np.r_[0, test[j].numpy()],
                        color="#ac9fd0", alpha=0.7, linewidth=1)
            ax.plot(np.arange(length + 1), np.r_[0, shapes[i].numpy()], color="#5422a9", linewidth=2.5)
            ax.axhline(0, color="gray", linewidth=0.6)
            ax.set_title(f"{length} days | Shape {i+1} | {len(indices)}/{len(test)} matches")
            ax.set_xlabel("Day")
            if i == 0:
                ax.set_ylabel("Normalized cumulative log return")
            matches.extend({"days": length, "shape": i + 1, "start": str(dates[j].date()),
                            "normalized_mse": test_cost[j].item()} for j in indices.tolist())
            report.append({"days": length, "shape": i + 1, "training_assigned": len(observed),
                           "test_matches": len(indices), "test_windows": len(test),
                           "threshold_mse": threshold.item(), "shape_values": shapes[i].tolist(),
                           "example_dates": [str(dates[j].date()) for j in closest.tolist()],
                           "test_template_mse": test_cost.mean().item(),
                           "test_single_mean_mse": distances(test, train.mean(0, keepdim=True)).mean().item()})
    fig.suptitle("SOL only | learned shapes (dark) and closest 2026 matches (light)")
    fig.tight_layout()
    fig.savefig(args.output / "learned_shapes.png", dpi=155)
    plt.close(fig)
    pd.DataFrame(matches, columns=["days", "shape", "start", "normalized_mse"]).to_csv(
        args.output / "matches.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2))
    print(pd.DataFrame(report).drop(columns="shape_values").to_string(index=False))


if __name__ == "__main__":
    main()
