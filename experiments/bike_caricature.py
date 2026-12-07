"""A small, chronological experiment on visual cues in bike demand."""
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("artifacts/bike-caricature")
OUT.mkdir(parents=True, exist_ok=True)
with ZipFile(Path("data/uci-bike.zip")) as archive:
    data = pd.read_csv(archive.open("hour.csv"))
daily = data.pivot(index="dteday", columns="hr", values="cnt")
morning = list(range(6, 11))
evening = list(range(12, 21))
daily = daily.dropna(subset=morning + evening)
work = data.groupby("dteday").workingday.first().loc[daily.index].to_numpy()
counts = daily[morning + evening].to_numpy()
logged = np.log1p(counts)
train = daily.index < "2012-01-01"
test = ~train
center = np.stack([logged[train & (work == w)].mean(axis=0) for w in (0, 1)])
reference = center[work]
residual = logged - reference
past = residual[:, :5]
future = residual[:, 5:]
level = past.mean(axis=1, keepdims=True)
shape = past - level

def fit_predict(inputs):
    design = np.column_stack([np.ones(len(inputs)), work, inputs])
    x = design[train]
    penalty = np.diag([0, 0] + [10] * inputs.shape[1])
    coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ future[train])
    return design @ coefficients + reference[:, 5:]

predictions = {
    "calendar": reference[:, 5:],
    "calendar_and_morning_level": fit_predict(level),
    "calendar_level_and_shape": fit_predict(np.column_stack([level, shape])),
}
actual = counts[:, 5:]
losses = {name: np.abs(np.expm1(prediction[test]) - actual[test]).mean(axis=1)
          for name, prediction in predictions.items()}

# Remove only the differences between adjacent hours inside each pair, keeping its mean.
ablation = {}
for i in range(4):
    reduced = shape.copy()
    reduced[:, i:i+2] = reduced[:, i:i+2].mean(axis=1, keepdims=True)
    predicted = fit_predict(np.column_stack([level, reduced]))
    ablation[f"{morning[i]:02d}-{morning[i+1]:02d}"] = float(
        np.abs(np.expm1(predicted[test]) - actual[test]).mean())
delta = losses["calendar_level_and_shape"] - losses["calendar_and_morning_level"]
rng = np.random.default_rng(42)
starts = rng.integers(len(delta), size=(5000, (len(delta)+6)//7))
blocks = ((starts[:, :, None] + np.arange(7)) % len(delta)).reshape(5000, -1)[:, :len(delta)]

# Draw two real, equally sized training groups with early versus late rise.
contrast = shape[:, -1] - shape[:, 1]
working_train = train & (work == 1)
low, high = np.quantile(contrast[working_train], [.25, .75])
groups = [working_train & (contrast <= low), working_train & (contrast >= high)]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for group, name, color in zip(groups, ["Lower late/early contrast", "Higher late/early contrast"],
                              ["#206d8b", "#9d3f72"]):
    axes[0].plot(morning, shape[group].mean(axis=0), "o-", color=color, label=name)
    axes[1].plot(evening, counts[group, 5:].mean(axis=0), "o-", color=color, label=name)
axes[0].set(title="Morning shape after removing average level", xlabel="Hour", ylabel="Log-demand deviation")
axes[1].set(title="Observed continuation in training examples", xlabel="Hour", ylabel="Average rentals")
for ax in axes:
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(OUT / "caricature.png", dpi=160)
plt.close(fig)

result = {
    "train_days": int(train.sum()), "test_days": int(test.sum()),
    "test_mae_rentals_per_hour": {name: float(values.mean()) for name, values in losses.items()},
    "test_pair_ablation_mae": ablation,
    "shape_minus_level_mae_approx_block_interval": np.quantile(delta[blocks].mean(axis=1), [.025, .975]).tolist(),
    "training_chart_group_sizes": [int(group.sum()) for group in groups],
}
(OUT / "results.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
