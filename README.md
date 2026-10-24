# FinBERT News-Sentiment Signal for S&P 500 Stocks

A cross-sectional equity signal built from financial news headlines: headlines are scored with
[FinBERT](https://huggingface.co/ProsusAI/finbert), aligned to NYSE trading days, aggregated to a
daily stock-level sentiment score, and tested as a predictor of next-day returns.

All numbers below are printed by the notebook (`finbert_sentiment_signal.ipynb`).

## Pipeline

1. **Data** — 1,400,469 headlines from the Kaggle
   [Massive Stock News Analysis DB](https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests)
   (`analyst_ratings_processed.csv`), filtered to **328,497 headlines on 384 S&P 500 stocks (2009–2020)**.
2. **Time alignment** — headlines before the 4 pm close count toward the same trading day; later
   headlines roll to the next NYSE session (`pandas_market_calendars`).
3. **Scoring** — FinBERT on GPU in chunks with parquet checkpoints; score = P(positive) − P(negative).
4. **Aggregation** — daily mean sentiment and headline count per stock (169,637 stock-days).
5. **Returns** — daily prices for the same universe; forward 1/2/3/5/10-day returns.

## Results

| Test | Result |
|---|---|
| Mean daily rank IC (Spearman, 1-day) | **0.0071** over 2,720 days (t ≈ 2.27); IC > 0 on 52.4% of days |
| IC decay | 0.0071 (1d) → 0.0053 (2d) → 0.0042 (3d) → 0.0041 (5d) → 0.0030 (10d) |
| Long-short decile spread (D10 − D1), Fama–French 3-factor | daily alpha **0.06%** (t = 2.73); market beta ≈ 0 |
| Turnover | 96.2% per day → 24.2% annual cost drag at 10 bp |
| Holding period, net of 10 bp | 1-day: +14.8% gross / −10.4% net; 10-day hold: +10.1% gross / +7.6% net |

## Takeaways

- The signal carries real but small information (positive IC, significant 3-factor alpha), and it
  decays within days.
- Trading costs dominate at daily rebalancing; lengthening the holding period is what keeps the
  spread positive after costs.

## Run

The notebook was run on Google Colab with a GPU (`/content/drive/MyDrive/sentiment_project`).
Download the Kaggle CSV into that folder, then run the cells in order. Dependencies:
`transformers torch pandas numpy pyarrow yfinance pandas_market_calendars statsmodels scipy`.
