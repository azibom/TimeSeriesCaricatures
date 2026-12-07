![A caricaturist sketches an exaggerated dip while a time-series chart poses on a stool.](figures/chart-caricature.png)

# Time Series Caricatures

**What would a caricaturist keep from a chart?** This research prototype learns a small visual atlas of recurring price shapes, then asks which strokes make each shape recognizable. A separate experiment checks whether recognition says anything about what happens next.

The current case study uses daily SOL closes. A small convolutional autoencoder learns from chart images drawn at five durations. The atlas holds representative images of historical families. A later window can match a family or receive no match. The model can also display several historical continuations without presenting them as probabilities.

| Visual atlas | The eraser test |
| --- | --- |
| [![Fourteen visual motif families from SOL history](figures/atlas.png)](figures/atlas.png) | [![Three SOL examples before and after the same stroke is erased](figures/p07_before_after.png)](figures/p07_before_after.png) |

### What the prototype found

- **An image atlas is feasible.** The 2024 fit produced 14 candidate families from 8-, 12-, 18-, 26-, and 36-day views. The number of clusters was preselected.
- **Some strokes carry more identity than others.** In family P07, replacing the stroke selected on 2024 with a straight segment changed the label in all 3 inspected 2026 occurrences. Other strokes changed the label in 2 of 9 edits. This is a small, exploratory result about model recognition.
- **Shape similarity did not establish predictive value.** Across 67 SOL dates in 2026, the adjusted historical-analogue method had 6.04 percentage points of mean absolute five-day path error versus 4.13 for a flat-price forecast. The block-shuffle control also did not show a clear excess of atlas matches in real SOL.

[Full results and limitations](docs/results.md) · [Research journey and roadmap](docs/research-journey.md) · [State of the art and related work](docs/related-work.md)

### Reproduce the main experiment

Run from the repository root with Python 3.13. The commands below use the Python interpreter in your active environment. The model runs on CPU.

```bash
python -m pip install -r requirements.txt
python experiments/download_data.py --dataset crypto
python experiments/sol_visual_atlas.py --output artifacts/sol-reproduction
```

The last command trains the encoder, rebuilds the atlas and runs the forecasting and erasure audits. It writes plots, a model checkpoint and JSON reports into the output directory. Network access is needed for the initial download. Published figures and summary results are included. [Data inputs and source details](data/README.md)

### Explore the earlier experiments

```bash
python experiments/sol_caricature.py --csv data/crypto_2024_2025.csv
python experiments/sol_motifs.py --csv data/crypto_2024_2025.csv
python experiments/sol_feature_model.py
python experiments/sol_own_shapes.py
python experiments/sol_chart_continuation.py
python experiments/download_data.py --dataset bike
python experiments/bike_caricature.py
```

```text
experiments/  Runnable scripts for each stage
docs/         Research journey, literature and evaluation
figures/      Figures from completed runs
results/      Machine-readable summaries from completed runs
data/         Data sources and download instructions
```

This is an exploratory research repository. The 2026 SOL period was used across several iterations. A fresh period and additional assets are needed for a confirmatory evaluation.
