import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sol_caricature as source

OUT = Path("artifacts/sol-feature-model")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path("data/crypto_2026.csv")
if not CACHE.exists():
    source.START, source.END = date(2026, 1, 1), date(2026, 12, 7)
    panel = pd.concat([source.fetch(asset) for asset in source.ASSETS], axis=1)
    panel.to_csv(CACHE, index_label="date")

old = pd.read_csv("data/crypto_2024_2025.csv", index_col="date")
new = pd.read_csv(CACHE, index_col="date")
prices = pd.concat([old, new]).sort_index()[source.ASSETS]
assert list(prices.index) == list(pd.date_range("2024-01-01", "2026-12-06").strftime("%Y-%m-%d"))
assert np.isfinite(prices.to_numpy()).all() and (prices > 0).all().all()
returns = np.log(prices).diff().dropna()
returns.index = pd.to_datetime(returns.index)

NAMES = ["absolute move", "positive jump", "negative jump", "drawdown", "directional persistence"]

def features(year):
    data = returns.loc[str(year)]
    count = len(data) // 20
    r = data.iloc[:count * 20].to_numpy().reshape(count, 20, 5)
    path = np.concatenate([np.zeros((count, 1, 5)), r.cumsum(axis=1)], axis=1)
    move = abs(path[:, -1])
    return np.stack([
        move, r.max(axis=1), -r.min(axis=1),
        (np.maximum.accumulate(path, axis=1) - path).max(axis=1),
        move / np.maximum(abs(r).sum(axis=1), 1e-12),
    ], axis=-1)

train, dev, test = (features(year) for year in (2024, 2025, 2026))
scale = train.reshape(-1, len(NAMES)).std(axis=0)
assert (scale > 0).all()
diff = torch.tensor((train[:, :1] - train[:, 1:]) / scale, dtype=torch.float64)
weights = torch.zeros(len(NAMES), dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.LBFGS([weights], max_iter=100, line_search_fn="strong_wolfe")

def closure():
    optimizer.zero_grad()
    loss = torch.nn.functional.softplus(-(diff @ weights)).mean() + .2 * weights.square().sum()
    loss.backward()
    return loss

optimizer.step(closure)
w = weights.detach().numpy()

def rates(scores):
    sol = scores[:, :1]
    peers = scores[:, 1:]
    return {"windows": len(scores),
            "pairwise_win_rate": float(((sol > peers) + .5 * (sol == peers)).mean()),
            "top_rank_rate": float(((sol == scores.max(axis=1, keepdims=True)).ravel() /
                                    (scores == scores.max(axis=1, keepdims=True)).sum(axis=1)).mean())}

result = {"period_end": prices.index[-1], "feature_weights": dict(zip(NAMES, w.tolist())), "evaluation": {}}
for year, x in [(2024, train), (2025, dev), (2026, test)]:
    result["evaluation"][year] = {
        "model": rates(x / scale @ w),
        "lower_drawdown": rates(-x[:, :, 3]),
        "sol_lower_than_peer_median_drawdown": int((x[:, 0, 3] < np.median(x[:, 1:, 3], axis=1)).sum()),
        "median_drawdown_sol": float(np.median(-np.expm1(-x[:, 0, 3]))),
        "median_drawdown_peer": float(np.median(-np.expm1(-np.median(x[:, 1:, 3], axis=1)))),
    }
(OUT / "summary.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
