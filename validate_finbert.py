import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
KEY = ["stock","date","title"]
def normalize(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df.date, format="mixed", errors="coerce", utc=True)
    df["title"] = df.title.astype("string").str.strip()
    return df.dropna(subset=KEY).loc[lambda x: x.title.ne("")]


def session_at_open(times, schedule):
    positions = schedule.market_open.searchsorted(times, side="right")
    return schedule.index.take(positions)


def evaluate(panel):
    models = {"coverage_price": ["coverage", "momentum"],
              }
    if "dictionary" in panel:
        models["plus_dictionary"] = ["coverage", "momentum", "dictionary"]
    if "sentiment" in panel:
        models["plus_finbert"] = ["coverage", "momentum", "sentiment"]
        if "dictionary" in panel:
            models["plus_both"] = ["coverage", "momentum", "dictionary", "sentiment"]
    features = sorted(set(sum(models.values(), [])))
    panel = panel.copy()
    panel[features + ["forward"]] = panel.groupby("session")[features + ["forward"]].rank(pct=True)
    days = sorted(panel.session.unique())
    records = []
    for year in sorted(panel.session.dt.year.unique())[1:]:
        test = panel[panel.session.dt.year == year].copy()
        # Purge one full observed session at the boundary to keep training labels historical.
        previous = [day for day in days if day < test.session.min()]
        train = panel[panel.session < previous[-1]]
        if train.session.nunique() < 60:
            continue
        for name, cols in models.items():
            x = train[cols].assign(intercept=1)
            beta = np.linalg.lstsq(x, train.forward, rcond=None)[0]
            test[name] = test[cols].assign(intercept=1) @ beta
        for day, group in test.groupby("session"):
            record = {"session": day}
            for name in models:
                record[name] = group[name].corr(group.forward, method="spearman")
            records.append(record)
    if not records:
        raise ValueError("Insufficient data for year-forward evaluation")
    return pd.DataFrame(records).set_index("session").dropna()


"""Paired change in daily rank IC, circular moving-block bootstrap."""
import argparse
import numpy as np
import pandas as pd


def summarize(frame, baseline="coverage_price", block=20, draws=5000):
    paired = frame.dropna()
    if len(paired) < block:
        raise ValueError("Not enough matched sessions for block length")
    rng = np.random.default_rng(42)
    n = len(paired)
    starts = rng.integers(0, n, size=(draws, (n + block - 1) // block, 1))
    index = ((starts + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    for model in paired.columns.drop(baseline):
        difference = (paired[model] - paired[baseline]).to_numpy()
        interval = np.quantile(difference[index].mean(axis=1), [0.025, 0.975])
        print(model, "paired mean delta", difference.mean(), "95% interval", interval)


"""Reprice 1- and 10-session long-short books from the original Colab checkpoints."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal




def run_book(prices, scores, holding, fee=0.0005):
    """Daily close marks, 100% long and 100% short at each scheduled rebalance."""
    shares = pd.Series(0.0, index=prices.columns)
    cash = previous = 1.0
    records = []
    for i, (day, px) in enumerate(prices.iterrows()):
        owned = shares.ne(0)
        if px[owned].isna().any():
            raise ValueError(f"Missing close for held position on {day}")
        marks = shares * px.fillna(0)
        nav = cash + marks.sum()
        if nav <= 0:
            raise ValueError("Portfolio equity exhausted")
        traded = 0.0
        if i == len(prices) - 1 or i % holding == 0:
            target = marks * 0.0
            if i < len(prices) - 1 and day in scores.index:
                signal = scores.loc[day].where(px.notna()).dropna().sort_values(kind="stable")
                n = len(signal) // 10
                if n and signal.iloc[n-1] < signal.iloc[-n]:
                    target.loc[signal.index[:n]] = -nav / n
                    target.loc[signal.index[-n:]] = nav / n
            if px[target.ne(0)].isna().any():
                raise ValueError(f"Missing rebalance price on {day}")
            change = target - marks
            traded = change.abs().sum()
            cash -= change.sum() + fee * traded
            shares = target.div(px).fillna(0)
        end = nav - fee * traded
        records.append((day, (nav-previous)/previous, traded/previous, end/previous-1, end))
        previous = end
    return pd.DataFrame(records, columns=["session","gross_return","traded_per_equity","net_return","nav"]).set_index("session")


def main(folder, out):
    quotes = pd.read_parquet(folder / "prices_raw.parquet")
    prices = quotes.pivot(index="trading_date", columns="stock", values="close").sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
    news = normalize(pd.read_parquet(folder / "sentiment_final.parquet")).drop_duplicates(["date","stock","title","sentiment"])
    grouped = news.groupby(KEY, as_index=True).sentiment
    if (grouped.max() - grouped.min()).gt(1e-6).any() or not news.sentiment.between(-1,1).all():
        raise ValueError("Conflicting or invalid sentiment scores")
    news = grouped.mean().reset_index()
    cal = mcal.get_calendar("NYSE")
    schedule = cal.schedule(prices.index.min(), prices.index.max())
    prices = prices.reindex(schedule.index).where(lambda x: np.isfinite(x) & (x>0))
    news = news[news.stock.isin(prices.columns) & news.date.between(schedule.market_open.iloc[0],schedule.market_open.iloc[-1],inclusive="left")].copy()
    news["session"] = session_at_open(news.date, schedule)
    panel = news.groupby(["session","stock"]).agg(sentiment=("sentiment","mean"),coverage=("title","size"))
    panel["coverage"] = np.log1p(panel.coverage)
    scores = panel.sentiment.unstack()
    panel["momentum"] = (prices.shift(1)/prices.shift(6)-1).stack().reindex(panel.index)
    panel["forward"] = (prices.shift(-1)/prices-1).stack().reindex(panel.index)
    panel = panel.dropna().reset_index()
    panel = panel[panel.groupby("session").stock.transform("size") >= 5]
    out.mkdir(parents=True, exist_ok=True)
    evaluate(panel).to_csv(out/"paired_finbert_ic.csv")
    ic = pd.read_csv(out/"paired_finbert_ic.csv",index_col="session")
    print("FINBERT_IC",len(ic),ic.mean().to_dict(),flush=True)
    summarize(ic)
    eligible = scores.count(axis=1).ge(10)
    if not eligible.any():
        raise ValueError("No session with ten scored stocks")
    window = prices.loc[scores.index[eligible][0]:scores.index[-1]]
    for holding in (1,10):
        daily = run_book(window, scores, holding)
        daily.to_csv(out/f"book_{holding}d.csv")
        print(f"{holding} sessions: net CAGR {daily.nav.iloc[-1]**(252/(len(daily)-1))-1:.2%}")



if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Evaluate saved FinBERT scores and adjusted daily closing prices.")
    cli.add_argument("folder", type=Path, help="Contains sentiment_final.parquet and prices_raw.parquet")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    main(args.folder, args.output)

