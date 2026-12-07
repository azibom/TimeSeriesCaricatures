"""Compare shape-only forecasts with context-aware and selective forecasts."""
import json
import numpy as np


def audit_forecasts(prices, records, codes, families, top_at, nearest, all_d, continuation, output):
    prices_log = np.log(prices.to_numpy())
    lengths = np.array([length for _, length in records])
    volatility = np.array([
        np.sqrt(np.mean(np.diff(prices_log[end-length+1:end+1])**2))
        for end, length in records
    ]).clip(1e-6)
    historical = {}
    for family in families:
        for index in family[1]:
            end = records[index][0]
            historical[end] = abs(continuation(index)[-1])
    typical_move = float(np.median(list(historical.values())))
    observations = []
    horizon = 5
    for end in range(35, len(prices)-horizon, horizon):
        year = prices.index[end].year
        if year not in (2025, 2026) or prices.index[end+horizon].year != year:
            continue
        index = top_at(end)
        family = nearest[index]
        members = np.asarray(families[family][1])
        shape_distance = ((codes[members]-codes[index])**2).mean(axis=1)
        length_gap = abs(np.log(lengths[members]/lengths[index]))
        amplitude_gap = abs(np.log(volatility[members]/volatility[index]))
        context_distance = shape_distance + .25*length_gap**2 + .25*amplitude_gap**2
        visual = members[np.argsort(shape_distance)[:3]]
        comparable = members[np.argsort(context_distance)[:3]]
        paths_visual = np.array([continuation(j)[1:] for j in visual])
        paths_context = np.array([continuation(j)[1:] for j in comparable])
        # Normalize historical log returns by local daily volatility, then restore current scale.
        scaled = np.expm1(np.log1p(paths_context/100) *
                          (volatility[index]/volatility[comparable]).clip(.5, 2)[:, None])*100
        actual = continuation(index)[1:]
        error = lambda prediction: float(abs(prediction-actual).mean())
        observations.append({
            "date": str(prices.index[end].date()), "year": year,
            "family": f"P{family+1:02}",
            "shape_distance": float(all_d[index, family]),
            "context_distance": float(np.mean(np.sort(context_distance)[:3])),
            "disagreement": float(np.std(scaled, axis=0).mean()/(100*volatility[index])),
            "move_unconditional": float(abs(typical_move-abs(actual[-1]))), "move_visual": float(abs(np.median(abs(paths_visual[:, -1]))-abs(actual[-1]))), "move_scaled": float(abs(np.median(abs(scaled[:, -1]))-abs(actual[-1]))), "flat": error(0), "shape": error(np.median(paths_visual, axis=0)),
            "shape_context": error(np.median(paths_context, axis=0)),
            "shape_context_scaled": error(np.median(scaled, axis=0)),
        })

    calibration = [r for r in observations if r["year"] == 2025]
    test = [r for r in observations if r["year"] == 2026]
    metrics = ["flat", "shape", "shape_context", "shape_context_scaled", "move_unconditional", "move_visual", "move_scaled"]
    def summary(rows):
        return {"dates": len(rows), **{key: float(np.mean([r[key] for r in rows])) if rows else None
                                       for key in metrics}}
    # CDF based on 2025 only keeps distance and dispersion on comparable scales.
    refs = {key: np.sort([r[key] for r in calibration])
            for key in ("context_distance", "disagreement")}
    def joint_score(row):
        return float(np.mean([np.searchsorted(values, row[key], side="right")/len(values)
                              for key, values in refs.items()]))
    original_gate = lambda r: r["shape_distance"]
    gates = {}
    for name, score in (("shape_only", original_gate), ("context_and_agreement", joint_score)):
        threshold = float(np.quantile([score(row) for row in calibration], .30))
        gates[name] = {
            "threshold": threshold,
            "validation": summary([r for r in calibration if score(r) <= threshold]),
            "test": summary([r for r in test if score(r) <= threshold]),
        }
    # Matched coverage is retrospective and only measures the ability to rank opportunities.
    count = min(item["test"]["dates"] for item in gates.values())
    equal = {"shape_only": summary(sorted(test, key=original_gate)[:count]),
             "context_and_agreement": summary(sorted(test, key=joint_score)[:count])}
    result = {"validation": summary(calibration), "test": summary(test), "gates": gates,
              "retrospective_equal_coverage": equal}
    (output / "forecast_audit.json").write_text(json.dumps(result, indent=2))
    (output / "forecast_days.json").write_text(json.dumps(observations, indent=2))
    print(json.dumps(result, indent=2))
