# FinBERT News-Sentiment Signal for S&P 500 Stocks

A cross-sectional equity signal built from financial news headlines: headlines are scored with
[FinBERT](https://huggingface.co/ProsusAI/finbert), aligned to NYSE trading days, aggregated to a
daily stock-level sentiment score, and tested as a predictor of next-day returns.

The first table reports the original notebook (`finbert_sentiment_signal.ipynb`). The validation below uses a separate reconstruction and a stricter information cutoff.

## Pipeline

1. **Data** — 1,400,469 headlines from the Kaggle
   [Massive Stock News Analysis DB](https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests)
   (`analyst_ratings_processed.csv`), filtered to **328,497 headlines on 384 S&P 500 stocks (2009–2020)**.
2. **Time alignment** — headlines before the 4 pm close count toward the same trading day; later
   headlines roll to the next NYSE session (`pandas_market_calendars`).
3. **Scoring** — FinBERT on GPU in chunks with parquet checkpoints; score = P(positive) − P(negative).
4. **Aggregation** — daily mean sentiment and headline count per stock (169,637 stock-days).
5. **Returns** — daily prices for the same universe; forward 1/2/3/5/10-day returns.

## Original notebook results

| Test | Result |
|---|---|
| Mean daily rank IC (Spearman, 1-day) | **0.0071** over 2,720 days (t ≈ 2.27); IC > 0 on 52.4% of days |
| IC decay | 0.0071 (1d) → 0.0053 (2d) → 0.0042 (3d) → 0.0041 (5d) → 0.0030 (10d) |
| Long-short decile spread (D10 − D1), Fama–French 3-factor | daily alpha **0.06%** (t = 2.73); market beta ≈ 0 |

## Held-out FinBERT comparison

Re-scored 327,730 distinct raw headline records covering the 372 tickers in the saved local universe. This reconstruction differs from the original 384-stock notebook. Across 2,629 held-out trading sessions:

| Next-day stock ranking | Mean daily Spearman IC |
|---|---:|
| Headline count and trailing five-session price momentum | 0.00350 |
| Same features plus FinBERT sentiment | 0.00301 |
| Paired change (95% block-bootstrap interval) | −0.00049 [−0.00362, +0.00257] |

The interval spans zero. In this test, headline sentiment did not reliably improve stock rankings over the coverage-and-price baseline.

## Holding-period backtest

Daily portfolio marks and actual trade costs produce a net CAGR of **−39.36%** for a one-session hold and **−4.63%** for a ten-session hold. Both results are simulations. The original +7.6% ten-day figure incorrectly annualized overlapping multi-day returns and has been superseded.

## Reproduce

To reproduce the 372-ticker data reconstruction on CUDA, install `kagglehub transformers torch yfinance tqdm` and run `python rebuild_checkpoints.py`, then pass `finbert_rerun` as the checkpoint directory below. Historical vendor prices can be revised.

The original notebook scores financial news with `ProsusAI/finbert` and saves two checkpoints: `sentiment_final.parquet` (stock, date, title, sentiment) and `prices_raw.parquet` (trading_date, stock, close). Use adjusted closes. To run the validation from those checkpoints:

```sh
python -m pip install pandas numpy pyarrow scipy pandas_market_calendars
python validate_finbert.py CHECKPOINT_DIRECTORY results
```

The comparison uses the same news-covered stock-days in both models, freezes inputs at the NYSE open, and forecasts the close-to-next-close return. Each test year is held out chronologically. Uncertainty is a paired 20-session block bootstrap. The long-short book allocates 100% of equity to each side on rebalance days, holds shares between rebalances, and charges 5 bp per dollar traded, including final liquidation. The ten-session strategy uses a single rebalance schedule. Results describe a retrospective ticker universe and exclude borrow and financing costs.
