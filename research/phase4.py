"""Walk-forward return-direction forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1] / "data"
COST = 0.0005  # one-way cost, as in Phase 2


def features(p):
    """Only prices through the signal close enter these columns."""
    x = pd.DataFrame(index=p.index)
    r = p.pct_change()
    for lag in range(4):
        x[f"return_lag_{lag}"] = r.shift(lag)
    for days in (5, 20):
        x[f"momentum_{days}"] = p.pct_change(days)
        x[f"volatility_{days}"] = r.rolling(days).std() * np.sqrt(252)
    mid = p.rolling(20).mean()
    x["price_vs_ma20"] = p / mid - 1
    x["ma20_vs_ma50"] = mid / p.rolling(50).mean() - 1

    # RSI with Wilder's smoothing, seeded by the first 14 changes.
    def smooth(changes):
        values = changes.iloc[14:].copy()
        values.iloc[0] = changes.iloc[1:15].mean()
        return values.ewm(alpha=1 / 14, adjust=False).mean()

    gains = smooth(p.diff().clip(lower=0))
    losses = smooth((-p.diff()).clip(lower=0))
    x["rsi14"] = (100 * gains / (gains + losses)).fillna(50)

    # Scale the MACD and its signal line by price for comparison across years.
    macd = p.ewm(span=12, adjust=False).mean() - p.ewm(span=26, adjust=False).mean()
    x["macd_ratio"] = macd / p
    x["macd_signal_ratio"] = macd.ewm(span=9, adjust=False).mean() / p
    width = 4 * p.rolling(20).std(ddof=0)
    x["band_width"] = width / mid
    x["band_position"] = 0.5 + ((p - mid) / width.replace(0, np.nan)).fillna(0)
    return x


def models():
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=40, random_state=42),
        "Random forest": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=20, random_state=42
        ),
    }


def run(folder=ROOT):
    p = pd.read_csv(folder / "indicators.csv", parse_dates=["Date"], index_col="Date")["Close"]
    if (
        len(p) < 300
        or not p.index.is_monotonic_increasing
        or not p.index.is_unique
        or not np.isfinite(p).all()
        or (p <= 0).any()
    ):
        raise ValueError("Check the dates and closing prices in indicators.csv")
    x = features(p)
    # Decide at close t, enter at t+1 and measure through t+2.
    outcome = p.shift(-2) / p.shift(-1) - 1
    split = int(0.70 * len(p))
    test = np.arange(split, len(p) - 2)
    daily = pd.DataFrame(index=p.index[test])
    daily.index.name = "Signal date"
    daily["Entry"] = p.index[test + 1]
    daily["End"] = p.index[test + 2]
    daily["Return"] = outcome.iloc[test]
    daily["Buy and hold"] = 1.0
    for number, block in enumerate(np.array_split(test, 3), 1):
        # Exclude two rows to keep every training outcome before the block.
        train = x.iloc[: block[0] - 2].dropna()
        assert train.index[-1] < p.index[block[0] - 2]
        target = (outcome.loc[train.index] > 0).astype(int)
        dates = p.index[block]
        daily.loc[dates, "Block"] = number
        for name, model in models().items():
            model.fit(train, target)
            daily.loc[dates, name] = model.predict_proba(x.iloc[block])[:, 1]

    summaries = []
    for name in ["Buy and hold", *models()]:
        invested = (daily[name] > 0.5).astype(int)
        orders = invested.diff().fillna(invested.iloc[0]).abs()
        growth = (1 - COST * orders) * (1 + daily.Return * invested)
        wealth = growth.cumprod()
        drawdown = wealth / wealth.cummax().clip(lower=1) - 1
        daily[name + " wealth"] = wealth
        correct = invested == (daily.Return > 0)
        summary = dict(
            Model=name,
            Accuracy=correct.mean(),
            Exposure=invested.mean(),
            Orders=int(orders.sum()),
            Net=wealth.iloc[-1] - 1,
            Drawdown=drawdown.min(),
        )
        for i in (1, 2, 3):
            summary[f"Block {i}"] = growth[daily.Block == i].prod() - 1
        summaries.append(summary)
    scores = pd.DataFrame(summaries).set_index("Model")
    x.dropna().to_csv(folder / "phase4_features.csv")
    daily.to_csv(folder / "phase4_predictions.csv")
    scores.to_csv(folder / "phase4_scores.csv")
    print(
        len(x.columns),
        "features |",
        len(test),
        "intervals |",
        daily.Entry.iloc[0].date(),
        "to",
        daily.End.iloc[-1].date(),
    )
    print(scores.to_string(float_format=lambda v: f"{v:.2%}"))
    print("Block returns include costs. Prediction columns give probabilities of an up day.")
    return scores


if __name__ == "__main__":
    run()
