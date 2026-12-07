# Experimental results

## Visual atlas on daily SOL

A CPU convolutional autoencoder trained for 24 epochs on 32×32 chart images from 2024. The pipeline fixes five window lengths and 14 provisional clusters. It normalizes the canvas in both dimensions, retaining shape while suppressing absolute duration and amplitude. It then uses 2025 to set an acceptance cutoff and examines 2026 through December 6. The encoder learns image reconstruction rather than a dedicated motif-discovery objective.

[Atlas](../figures/atlas.png) · [Illustrative historical continuations](../figures/latest.png) · [Model summary](../results/results.json)

## Erasure and control

For each eligible family, the most disruptive of four strokes was selected using accepted 2024 events. The same stroke was replaced with a straight segment in accepted 2026 events. It produced a larger mean reduction in separation from the nearest competing family than the average alternative stroke in 5 of 9 eligible families. P07 switched labels in 3/3 selected-stroke edits and 2/9 alternative edits. Each edited chart is currently normalized again, so the perturbation can also change the vertical reference of the chart. The eraser measures the behaviour of the fitted encoder and family assignment. Human recognition was not measured.

The frozen atlas accepted 4/8 non-overlapping 2026 queries. In 40/99 surrogates formed by permuting seven-day return blocks it accepted at least 4/8. This pilot preserves returns within blocks and tests the existing atlas on shuffled series. It does not relearn atlases for the null or establish significant recurrence.

[Before and after](../figures/p07_before_after.png) · [Erasure and control summary](../figures/eraser.png) · [Exact results](../results/eraser.json)

## Forecast audit

| Method | Mean absolute path error over days 1–5, in percentage points |
| --- | ---: |
| Image shape only | 6.27 |
| Shape with duration and volatility matching | 6.58 |
| Shape, context and rescaled continuations | 6.04 |
| Flat price | 4.13 |

The comparison uses the same 67 replay dates. With an acceptance rule based on context and continuation agreement, the rescaled model scored 6.39 against 4.11 for flat price on the same 11 accepted dates. Percentile match scores indicate distance relative to calibration examples, not probabilities of future outcomes. The illustrative future paths are historical analogues.

[Full forecast audit](../results/forecast_audit.json)

## Non-financial sanity check

On UCI Bike Sharing, a ridge model using the shape of the morning demand profile lowered afternoon and evening MAE from 88.32 to 80.11 rentals/hour relative to calendar plus morning level. It trained on 359 days in 2011 and tested on 364 days in 2012. This was a separate, numeric experiment rather than a validation of the image atlas.

[Demand profiles](../figures/bike-demand.png) · [Exact results](../results/bike-demand.json)
