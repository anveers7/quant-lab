"""Generate model summaries locally. Only derived statistics leave the price directory."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TICKERS = "SPY QQQ AAPL MSFT NVDA GLD TLT".split()
N = 504
BLOCK = 63
BASE = "Historical up rate"
MODELS = ["Logistic regression", "Random forest", "XGBoost"]


def features(close):
    if (
        not close.index.is_unique
        or not close.index.is_monotonic_increasing
        or close.index.hasnans
        or not np.isfinite(close).all()
        or (close <= 0).any()
    ):
        raise ValueError("Expected positive adjusted prices ordered by unique dates")
    daily = close.pct_change(fill_method=None)
    x = pd.DataFrame({f"ret{n}": close.pct_change(n) for n in (1, 5, 20)})
    x["vol20"] = daily.rolling(20).std()
    x["trend50"] = close / close.rolling(50).mean() - 1
    x = x.dropna()
    # Label at t becomes observable at t+1. Keep the latest row unlabeled.
    y = daily.gt(0).astype(float).shift(-1).loc[x.index]
    return x, y


def predict(x, y, start, stop):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    train = x.iloc[:start]
    labels = y.iloc[:start].astype(int)
    test = x.iloc[start:stop]
    if len(train) < 252 or labels.nunique() != 2:
        raise ValueError("Training needs at least 252 labeled observations and both classes")
    models = [
        make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=500)),
        RandomForestClassifier(
            n_estimators=100, max_depth=4, min_samples_leaf=20, random_state=20, n_jobs=1
        ),
        XGBClassifier(
            n_estimators=60,
            max_depth=2,
            learning_rate=0.04,
            min_child_weight=10,
            random_state=20,
            n_jobs=1,
            eval_metric="logloss",
        ),
    ]
    out = pd.DataFrame(index=test.index)
    for name, model in zip(MODELS, models):
        out[name] = model.fit(train, labels).predict_proba(test)[:, 1]
    out[BASE] = labels.mean()
    return out


def evaluate(close, ticker):
    x, y = features(close)
    end = len(x) - 1
    if end - N < 252:
        raise ValueError("Insufficient price history")
    predictions = pd.concat([predict(x, y, j, j + BLOCK) for j in range(end - N, end, BLOCK)])
    truth = y.loc[predictions.index]
    current = predict(x, y, end, end + 1).iloc[0]
    rows = []
    for model, prob in predictions.items():
        correct = (prob > 0.5) == truth.astype(bool)
        rows.append(
            dict(
                Ticker=ticker,
                Model=model,
                AsOf=x.index[-1].date(),
                Start=x.index[end - N].date(),
                Sessions=len(prob),
                Up=current[model],
                Accuracy=correct.mean(),
                Brier=((prob - truth) ** 2).mean(),
                **{
                    f"Block{i + 1}": correct.iloc[i * BLOCK : (i + 1) * BLOCK].mean()
                    for i in range(N // BLOCK)
                },
            )
        )
    return rows


def build(path):
    prices = pd.read_csv(path, index_col="Date", parse_dates=["Date"])
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Invalid Date column")
    table = pd.DataFrame([row for ticker in TICKERS for row in evaluate(prices[ticker], ticker)])
    table.to_csv(ROOT / "reports/direction.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/replay.csv")
