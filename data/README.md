# Data

Run from the repository root:

```bash
python experiments/download_data.py --dataset all
```

- **Crypto:** Daily UTC closing prices for SOL-USD, ETH-USD, AVAX-USD, ADA-USD and NEAR-USD. The downloader requests January 1, 2024 through December 6, 2026 inclusive, split across two CSVs. The main visual atlas and eraser consume only SOL. [Coinbase Exchange candle sample](https://github.com/coinbase-samples/exchange-scripts-py/blob/main/rest/exchange_get_product_candles.py)
- **Bike Sharing:** The original UCI ZIP, using the hourly Capital Bikeshare observations from 2011–2012. Days with missing required hourly observations are omitted rather than imputed. [UCI dataset](https://doi.org/10.24432/C5W894)

The scripts reuse existing local downloads. Use the downloader's refresh flag to re-fetch. The data files, run logs and checkpoints are excluded from Git. Repository figures and result summaries are included.
