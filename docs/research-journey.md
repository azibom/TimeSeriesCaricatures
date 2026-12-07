# Research journey

The project grew out of work on financial time-series forecasting. The new question was more descriptive: what recurring behaviors would a person notice after looking at the same chart for a long time? A visual caricature provided the design principle. Keep a few recognizable strokes, then exaggerate or highlight the distinctions that matter. Susan Brennan's work on computational caricature gives a precedent for representing distinctiveness relative to a reference. [Caricature Generator](https://www.jstor.org/stable/1578048)

| Stage | What we tried | What it taught us |
| --- | --- | --- |
| Peer-relative profile | Compare SOL with ETH, AVAX, ADA and NEAR in matched calendar windows using five hand-defined features. | Shallower drawdowns appeared repeatedly in 20-day windows. This described a feature and prompted a search for actual shapes. |
| Searching for motifs | Retrieve representative SOL paths and test their recurrence against peers. | Selected paths recurred, but the 2024 prototypes did not retain their peer-relative distinction in 2025. |
| Learned shapes from SOL alone | Optimize short drawable curves on 2024–2025 SOL paths and check later matches. | The data yielded weekly rises, weekly declines and longer stepwise declines. This moved the project from features to shapes. |
| Shape and continuation | Compare historical neighbours selected by full path versus overall return. Test a non-financial example on bike rentals. | The crypto forecast did not beat a constant historical probability. On bike rentals, morning shape reduced MAE from 88.32 to 80.11 rentals/hour relative to calendar and morning-level inputs. |
| Image atlas and erasure | Learn on raster chart images, cluster the learned representation, keep independent historical examples, and erase parts of recognized shapes. | A short section can matter disproportionately to recognition. Forecast tests and the synthetic control limit stronger claims. |

The planned study separates three questions.

1. **Discovery:** Does the method find a compact atlas of recognizable recurring shapes? Allow unassigned windows and compare stability under shifted window boundaries, repeated seeds and independently fit synthetic controls. Compare the image encoder with direct path distance, LoCoMotif and a simple trend baseline.
2. **Recognition:** Which section of a motif carries its identity? Hold chart axes fixed during erasure and compare with equal-length edits elsewhere. Evaluate on new assets and periods and run a blinded human chart-matching study. On synthetic motifs with inserted strokes, check that the method recovers the known discriminating segment.
3. **Continuation:** For which recognized families does the future differ from volatility- and duration-matched controls? Freeze the atlas and thresholds before testing. Compare predictive error at equal coverage, include a probability or distribution score, and report a flat-price baseline alongside the visual scenarios.

The central research question is whether recognizable, recurring visual structure can be measured independently of recurrence by chance and independently of forecast skill.
