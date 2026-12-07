# State of the art and related work

This is a map of the closest methods examined so far. The project makes no claim to a first or state-of-the-art result.

| Work | What it does | Relationship to this project |
| --- | --- | --- |
| [Matrix Profile / VALMOD](https://helios2.mi.parisdescartes.fr/~themisp/publications/sigmod18-valmod.pdf) | Finds recurring numerical subsequences over a range of lengths. | A baseline for multiscale discovery, using values instead of raster chart images. |
| [LoCoMotif](https://arxiv.org/abs/2311.17582) | Discovers motif sets with variable lengths and local time warping. | A strong baseline for recurrence across speeds. Our image resizing approximates global scale changes and does not provide equivalent local alignment. |
| [SIMIT](https://doi.org/10.3390/e21060566) | Ranks recurring motifs by information relative to a background model. | The closest precedent for defining what makes a pattern interesting. Our prototype measures the recognition effect of erasing a stroke. |
| [Learning Time-Series Shapelets](https://www.ismll.uni-hildesheim.de/pub/pdfs/grabocka2014e-kdd.pdf) | Learns short subsequences by optimizing a supervised classification objective. | Motivates learnable, drawable templates. The main atlas is learned without class or forecast labels. |
| [Stock Prediction by Searching for Similarities in Candlestick Charts](https://doi.org/10.1145/2591672) | Retrieves similar historical chart images and uses their later movements for prediction. | The closest precedent for visual financial analogues. Our pipeline first builds a fixed library from history and audits the parts of each learned shape. |
| [Stock Market Trend Prediction Using High-Order Information of Time Series](https://doi.org/10.1109/access.2019.2901842) | Mines recurring numerical motifs, reconstructs the series, then predicts direction with a CNN. | A direct precedent for discovering financial motifs before forecasting. Our prototype evaluates whether the discovered motif can be visually recognized, with forecasting as a separate experiment. |
| [SHIFT](https://doi.org/10.1109/TKDE.2026.3740796) | Forecasts by aggregating futures attached to matching subsequences, called f-shapelets. | A close baseline for motif continuations. Our visual scenarios retain multiple actual historical paths and can abstain. |
| [Shapelets-Enriched Selective Forecasting](https://arxiv.org/abs/2601.11821) | Uses shapelets to identify potentially unreliable forecasts from a separate model. | An explicit precedent for abstention, which therefore is not a novelty claim. |
| [Pattern Similarity Projection](https://www.tradingview.com/script/xQiC97uI-Pattern-Similarity-Projection/) | Displays multiple historical continuations on a live chart after numeric similarity matching. | A close precedent for the user-facing overlay. The research question here concerns the learned atlas and how to measure which strokes make a family recognizable. |

A testable contribution would combine **image-first discovery**, **controlled stroke removal** and **recognition measured by both a model and human readers**, with an independent test of future outcomes. A broader review of motif explanations and visual perception is needed before making a novelty claim about this combination.
