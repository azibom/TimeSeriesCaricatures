"""Test whether specific chart segments matter to a frozen visual atlas."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def run_eraser(prices, records, chart, model, codes, scales, centers, representatives,
               nearest, all_distances, threshold, output):
    values = np.log(prices.to_numpy())
    lookup = {pair: j for j, pair in enumerate(records)}
    lengths = sorted({length for _, length in records})
    family_count = len(representatives)
    rng = np.random.default_rng(42)

    def crop(series, index):
        end, size = records[index]
        return series[end-size+1:end+1]

    def encode(paths):
        encoded = []
        for offset in range(0, len(paths), 256):
            tile = torch.tensor(np.stack([chart(x) for x in paths[offset:offset+256]]))[:, None]
            with torch.no_grad():
                encoded.append(model.encode(tile).numpy())
        return (np.concatenate(encoded) - centers) / scales

    def distances(z):
        return ((z[:, None] - codes[representatives][None]) ** 2).mean(axis=-1)

    # A single query grid with room for a full 36-day input; the kept events do not overlap.
    selected = {}
    for year in (2024, 2026):
        candidates = []
        for end in range(max(lengths)-1, len(values)):
            if prices.index[end].year != year or prices.index[end-max(lengths)+1].year != year:
                continue
            idx = np.array([lookup[end, size] for size in lengths])
            chosen = idx[all_distances[idx].min(axis=1).argmin()]
            if all_distances[chosen, nearest[chosen]] <= threshold:
                candidates.append(chosen)
        # Within each family select independent occurrences in chronological order.
        groups = [[] for _ in range(family_count)]
        for idx in candidates:
            end, size = records[idx]
            family = nearest[idx]
            if year == 2024 and end+5 < len(values) and prices.index[end+5].year != year:
                continue
            if groups[family] and end-size+1 <= records[groups[family][-1]][0]:
                continue
            groups[family].append(idx)
        selected[year] = groups

    def erase(path, segment):
        # Four internally aligned candidate strokes, each with fixed fractional width.
        start = int(round(segment*(len(path)-1)/5))
        end = int(round((segment+2)*(len(path)-1)/5))
        result = path.copy()
        result[start:end+1] = np.linspace(path[start], path[end], end-start+1)
        return result

    def erasures(indices, family):
        paths = [erase(crop(values, idx), part) for idx in indices for part in range(4)]
        d = distances(encode(paths)).reshape(len(indices), 4, family_count)
        original = all_distances[np.asarray(indices)]
        rival = np.arange(family_count) != family
        before = original[:, rival].min(axis=1) - original[:, family]
        after = d[:, :, rival].min(axis=2) - d[:, :, family]
        return before[:, None]-after, d.argmin(axis=2) != family

    report = []
    for family, (train, test) in enumerate(zip(selected[2024], selected[2026])):
        if len(train) < 3 or len(test) < 3:
            continue
        training_effect, _ = erasures(train, family)
        chosen = int(training_effect.mean(axis=0).argmax())
        effect, swaps = erasures(test, family)
        control = np.arange(4) != chosen
        if family == 6:
            fig, axes = plt.subplots(2, len(test), figsize=(3*len(test), 5), squeeze=False)
            for column, idx in enumerate(test):
                end, _ = records[idx]
                original = crop(values, idx)
                edited = erase(original, chosen)
                result_family = distances(encode([edited])).argmin(axis=1)[0]
                axes[0, column].imshow(chart(original), cmap="gray_r", vmin=0, vmax=1)
                axes[0, column].set_title(f"{prices.index[end].date()} | P07")
                axes[1, column].imshow(chart(edited), cmap="gray_r", vmin=0, vmax=1)
                axes[1, column].set_title(f"After erasure | P{result_family+1:02}")
                for ax in axes[:, column]:
                    ax.axis("off")
            fig.suptitle("P07 | original above, erased stroke below")
            fig.tight_layout()
            fig.savefig(output / "p07_before_after.png", dpi=150)
            plt.close(fig)
        report.append({"family": f"P{family+1:02}", "selected_stroke": chosen+1,
                       "train_events": len(train), "test_events": len(test),
                       "mean_margin_drop": float(effect[:, chosen].mean()),
                       "control_margin_drop": float(effect[:, control].mean()),
                       "switches": int(swaps[:, chosen].sum()),
                       "control_switch_rate": float(swaps[:, control].mean())})

    # Use nonoverlapping 36-day query regions for the recurrence control.
    ends = np.array([end for end in range(max(lengths)-1, len(values), max(lengths))
                     if prices.index[end-max(lengths)+1].year == prices.index[end].year == 2026])
    query = np.array([lookup[end, size] for end in ends for size in lengths])
    def accepted(d):
        return int((d.min(axis=1).reshape(len(ends), -1).min(axis=1) <= threshold).sum())
    actual = accepted(all_distances[query])
    new_year = int(np.flatnonzero(prices.index.year == 2026)[0])
    returns = np.diff(values[new_year-1:])
    blocks = [returns[i:i+7] for i in range(0, len(returns), 7)]
    surrogate_counts = []
    for _ in range(99):
        reshuffled = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
        alternative = values.copy()
        alternative[new_year:] = values[new_year-1] + np.cumsum(reshuffled)
        surrogate_counts.append(accepted(distances(encode([crop(alternative, idx) for idx in query]))))

    result = {"eraser": report, "accepted_real": actual, "query_dates": len(ends),
              "surrogate_median": float(np.median(surrogate_counts)),
              "surrogate_range": [min(surrogate_counts), max(surrogate_counts)],
              "surrogates_at_least_real": sum(count >= actual for count in surrogate_counts),
              "surrogates": len(surrogate_counts)}
    (output / "eraser.json").write_text(json.dumps(result, indent=2))
    if report:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        labels = [r["family"] for r in report]
        x = np.arange(len(report))
        axes[0].bar(x-.18, [r["mean_margin_drop"] for r in report], .36, label="Selected on 2024")
        axes[0].bar(x+.18, [r["control_margin_drop"] for r in report], .36, label="Other strokes")
        axes[0].set(xticks=x, xticklabels=labels, ylabel="Drop in family separation", title="Eraser test on 2026")
        axes[0].legend()
        axes[1].hist(surrogate_counts, bins=np.arange(-.5, len(ends)+1.5), color="#aaa0cc")
        axes[1].axvline(actual, color="#6026a3", label="Real SOL")
        axes[1].set(xlabel="Accepted independent chart queries", title="7-day block shuffle control")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(output / "eraser.png", dpi=150)
        plt.close(fig)
    print(json.dumps(result, indent=2))
