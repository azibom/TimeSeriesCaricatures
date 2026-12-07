"""Discover reusable SOL chart families from images, then replay unseen chart ends."""
import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch import nn

LENGTHS = (8, 12, 18, 26, 36)
HORIZON = 5
SIDE = 32


def chart(path):
    # Fixed canvas removes overall width/height changes while retaining turn order.
    y = (path - path.min()) / max(np.ptp(path), 1e-10)
    points = list(zip(np.linspace(2, 29, len(y)), 29 - 27 * y))
    image = Image.new("L", (SIDE, SIDE))
    ImageDraw.Draw(image).line(points, fill=255, width=2)
    return np.asarray(image, dtype=np.float32) / 255


class ImageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv2d(1, 8, 3, 2, 1), nn.ReLU(),
                                    nn.Conv2d(8, 16, 3, 2, 1), nn.ReLU(),
                                    nn.Flatten(), nn.Linear(1024, 24))
        self.decode = nn.Sequential(nn.Linear(24, 1024), nn.ReLU(), nn.Unflatten(1, (16, 8, 8)),
                                    nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.ReLU(),
                                    nn.ConvTranspose2d(8, 1, 4, 2, 1))

    def forward(self, image):
        return self.decode(self.encode(image))


def independent(indices, records, limit):
    kept = []
    for idx in indices:
        end, length = records[idx]
        if all(end - length + 1 > records[j][0] + HORIZON or
               records[j][0] - records[j][1] + 1 > end + HORIZON for j in kept):
            kept.append(idx)
        if len(kept) == limit:
            break
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Download newer completed UTC candles")
    parser.add_argument("--output", type=Path, default=Path("artifacts/sol-visual-atlas"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prices = pd.concat([pd.read_csv(file, index_col="date").SOL for file in (
        "data/crypto_2024_2025.csv", "data/crypto_2026.csv")]).sort_index()
    prices.index = pd.to_datetime(prices.index)
    extra = args.output / "recent.csv"
    if args.refresh:
        import sol_caricature as source
        source.START = (prices.index[-1] + pd.Timedelta(days=1)).date()
        source.END = date.today()
        if source.START < source.END:
            source.fetch("SOL").sort_index().to_csv(extra, index_label="date")
    if extra.exists():
        prices = pd.concat([prices, pd.read_csv(extra, index_col="date", parse_dates=True).SOL]).sort_index()
    if not prices.index.equals(pd.date_range(prices.index[0], prices.index[-1])) or not (prices > 0).all():
        raise ValueError("Expected uninterrupted positive daily closes")
    logprice = np.log(prices.to_numpy())
    records = [(end, size) for end in range(max(LENGTHS)-1, len(prices)) for size in LENGTHS]
    def path(index):
        end, size = records[index]
        return logprice[end-size+1:end+1]

    images = torch.from_numpy(np.stack([chart(path(i)) for i in range(len(records))]))[:, None]
    train = np.array([i for i, (end, _) in enumerate(records)
                      if end+HORIZON < len(prices) and prices.index[end+HORIZON] < pd.Timestamp("2025-01-01")])
    torch.manual_seed(7)
    torch.set_num_threads(2)
    model = ImageModel()
    optim = torch.optim.Adam(model.parameters(), lr=.002)
    history = []
    for _ in range(24):
        losses = []
        for batch in images[train][torch.randperm(len(train))].split(128):
            optim.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(batch), batch, pos_weight=torch.tensor(5.0))
            loss.backward()
            optim.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    with torch.no_grad():
        codes = model.encode(images).numpy()
    scale = codes[train].std(axis=0).clip(1e-4)
    code_center = codes[train].mean(axis=0)
    codes = (codes - code_center) / scale
    rng = np.random.default_rng(7)
    centers = codes[rng.choice(train, 14, replace=False)].copy()
    def distance(indices, refs):
        return ((codes[indices, None] - refs[None]) ** 2).mean(axis=-1)
    for _ in range(35):
        groups = distance(train, centers).argmin(axis=1)
        for k in range(len(centers)):
            members = train[groups == k]
            if len(members):
                centers[k] = codes[members].mean(axis=0)
    d = distance(train, centers)
    groups = d.argmin(axis=1)
    families = []
    for k in range(len(centers)):
        mask = groups == k
        members = train[mask]
        if not len(members):
            continue
        ordered = members[d[mask, k].argsort()]
        examples = independent(ordered, records, 12)
        if len(examples) >= 5:
            families.append((k, examples))
    families.sort(key=lambda pair: -len(pair[1]))
    representatives = np.array([members[0] for _, members in families])
    if not len(representatives):
        raise ValueError("No repeatedly occurring families met the support rule")
    all_d = distance(np.arange(len(records)), codes[representatives])
    nearest = all_d.argmin(axis=1)
    lookup = {pair: i for i, pair in enumerate(records)}
    def top_at(end):
        candidates = np.array([lookup[end, length] for length in LENGTHS])
        return int(candidates[all_d[candidates].min(axis=1).argmin()])

    calibration = np.array([top_at(end) for end in range(max(LENGTHS)-1, len(prices))
                            if prices.index[end].year == 2025])
    calibration_scores = all_d[calibration, nearest[calibration]]
    cutoff = float(np.quantile(calibration_scores, .30))

    def continuation(i):
        end, _ = records[i]
        return np.expm1(logprice[end:end+HORIZON+1] - logprice[end]) * 100

    def scenarios(index, limit=3):
        _, relatives = families[nearest[index]]
        ranked = sorted(relatives, key=lambda member: float(np.mean((codes[member]-codes[index])**2)))
        return ranked[:limit]

    library = []
    cols = 4
    fig, axes = plt.subplots((len(families)+cols-1)//cols, cols, figsize=(12, 2.7*((len(families)+cols-1)//cols)))
    for ax in np.ravel(axes):
        ax.axis("off")
    for number, (ax, (_, members)) in enumerate(zip(np.ravel(axes), families), 1):
        representative = members[0]
        lengths = sorted({records[i][1] for i in members})
        library.append({"label": f"P{number:02}", "representative_length": records[representative][1],
                        "lengths_seen": lengths, "independent_examples_shown_max12": len(members),
                        "examples": [{"end": str(prices.index[records[i][0]].date()), "days": records[i][1]}
                                     for i in members]})
        ax.imshow(images[representative, 0], cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"P{number:02} | {min(lengths)}–{max(lengths)}d | {len(members)} examples")
    fig.tight_layout()
    fig.savefig(args.output / "atlas.png", dpi=150)
    plt.close(fig)

    replay = []
    for end in range(max(LENGTHS)-1, len(prices)-HORIZON, HORIZON):
        if prices.index[end].year != 2026:
            continue
        index = top_at(end)
        accepted = bool(all_d[index, nearest[index]] <= cutoff)
        if accepted:
            actual = continuation(index)[1:]
            predicted = np.median([continuation(j)[1:] for j in scenarios(index)], axis=0)
            replay.append((float(abs(predicted-actual).mean()), float(abs(actual).mean())))
        else:
            replay.append(None)

    index = top_at(len(prices)-1)
    match = float(all_d[index, nearest[index]])
    accepted = match <= cutoff
    percentile = float((calibration_scores >= match).mean() * 100)
    fig, ax = plt.subplots(figsize=(9, 4))
    trail = np.expm1(logprice[-45:] - logprice[-1]) * 100
    ax.plot(np.arange(-len(trail)+1, 1), trail, color="#252239", label="Observed")
    ax.axvspan(-records[index][1]+1, 0, color="#844bd0", alpha=.10)
    paths = []
    if accepted:
        for i in scenarios(index):
            points = continuation(i)
            end, size = records[i]
            event = str(prices.index[end].date())
            ax.plot(range(HORIZON+1), points, alpha=.50, linestyle="--", label=f"{event} | {size}d")
            paths.append({"historical_match_end": event, "length": size, "path_pct": points.tolist()})
    ax.axvline(0, color="gray", linewidth=1)
    ax.set(title=f"SOL | {prices.index[-1].date()} UTC | " +
           (f"P{nearest[index]+1:02} · historical scenarios" if accepted else "No accepted match"),
           xlabel="Days around last close", ylabel="Return relative to last close (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "latest.png", dpi=150)
    plt.close(fig)

    scored = np.array([entry for entry in replay if entry is not None]).reshape(-1, 2)
    report = {"loss_first": history[0], "loss_last": history[-1], "families": library,
              "latest": {"date": str(prices.index[-1].date()), "accepted": accepted,
                         "closest_label": f"P{nearest[index]+1:02}", "days": records[index][1],
                         "match_percentile_vs_2025": percentile, "scenarios": paths},
              "replay_2026": {"total": len(replay), "accepted": len(scored),
                              "scenario_mae_pct": float(scored[:, 0].mean()) if len(scored) else None,
                              "flat_mae_pct": float(scored[:, 1].mean()) if len(scored) else None}}
    (args.output / "results.json").write_text(json.dumps(report, indent=2))
    torch.save(model.state_dict(), args.output / "encoder.pt")
    print(json.dumps({**report, "families": len(families)}, indent=2))
    from sol_atlas_forecast_audit import audit_forecasts
    audit_forecasts(prices, records, codes, families, top_at, nearest, all_d, continuation, args.output)
    from sol_atlas_eraser import run_eraser
    run_eraser(prices, records, chart, model, codes, scale, code_center, representatives,
               nearest, all_d, cutoff, args.output)


if __name__ == "__main__":
    main()
