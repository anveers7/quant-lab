"""Nested, time-ordered feature study. No access to forward ledger files."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import risk_study as risk
from research.direction import BLOCK, TICKERS, N, features

REPORT = Path(__file__).parent / "reports/model_study.json"
ALPHAS = (1.0, 10.0, 100.0)
VARIANTS = [
    "Prior up rate",
    "Phase 23 ensemble",
    "Core logistic",
    "+ Technicals",
    "+ Regimes",
    "Tuned",
    "Calibrated",
]


def inputs(close, market):
    x, y = features(close)
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    x["RSI 14"] = (100 * up / (up + down)).fillna(50)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    x["MACD histogram"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    window = close.rolling(20)
    x["Bollinger %B"] = (
        0.5 + (close - window.mean()) / (4 * window.std().replace(0, np.nan))
    ).fillna(0.5)
    vol = market.pct_change().rolling(20).std()
    x["SPY above MA50"] = (market > market.rolling(50).mean()).astype(float)
    x["High SPY volatility"] = (vol > vol.rolling(126).median()).astype(float)
    return x.iloc[96:], y.iloc[96:]


def fit(x, y, end, alpha):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, max_iter=500)).fit(
        x[:end], y[:end]
    )


def rolling_logits(x, y, start, alpha):
    return np.concatenate(
        [fit(x, y, i, alpha).decision_function(x[i : i + BLOCK]) for i in (start, start + BLOCK)]
    )


def fold(x, y, i):
    # Two earlier folds tune regularization. Two disjoint later folds calibrate.
    if i < 4 * BLOCK + 252:
        raise ValueError("Need more history before validation")
    val = i - 4 * BLOCK
    cal = i - 2 * BLOCK
    loss = {a: np.mean((expit(rolling_logits(x, y, val, a)) - y[val:cal]) ** 2) for a in ALPHAS}
    alpha = min(loss, key=loss.get)
    logits = rolling_logits(x, y, cal, alpha)
    mapping = LogisticRegression(alpha=1.0).fit(logits[:, None], y[cal:i])
    test = x[i : i + BLOCK]
    tuned = fit(x, y, i, alpha)
    result = {"Prior up rate": np.full(BLOCK, y[:i].mean())}
    for label, k in zip(VARIANTS[2:5], (5, 8, 10)):
        result[label] = fit(x[:, :k], y, i, 10.0).predict_proba(test[:, :k])[:, 1]
    result["Tuned"] = tuned.predict_proba(test)[:, 1]
    result["Calibrated"] = mapping.predict_proba(tuned.decision_function(test)[:, None])[:, 1]
    return result, alpha, tuned


def importance(model, x, y, seed):
    rng = np.random.default_rng(seed)
    original = np.mean((model.predict_proba(x)[:, 1] - y) ** 2)
    changes = []
    for j in range(x.shape[1]):
        copies = np.tile(x, (10, 1))
        copies[:, j] = np.concatenate([rng.permutation(x[:, j]) for _ in range(10)])
        changes.append(
            np.mean((model.predict_proba(copies)[:, 1] - np.tile(y, 10)) ** 2) - original
        )
    return changes


def summarize(y, p):
    return {
        "Brier": float(np.mean((p - y) ** 2)),
        "Accuracy": float(np.mean((p > 0.5) == y)),
        "Mean estimate": float(p.mean()),
        "Observed up": float(y.mean()),
        "Count": len(y),
    }


def build():
    prices, bars = risk.load()
    ensemble = risk.probabilities(prices)
    days = prices.index[-N:]
    scores = {m: pd.DataFrame(index=ensemble.index) for m in VARIANTS}
    scores["Phase 23 ensemble"] = ensemble
    truth = pd.DataFrame(index=ensemble.index)
    assets = {}
    for n, ticker in enumerate(TICKERS):
        frame, labels = inputs(prices[ticker], prices.SPY)
        if not frame.index[-N - 1 : -1].equals(ensemble.index):
            raise ValueError("Signal dates do not match the execution window")
        x, y = frame.to_numpy(), labels.to_numpy()
        truth[ticker] = y[-N - 1 : -1]
        weights = []
        blocks = []
        for j in range(0, N, BLOCK):
            i = len(x) - N - 1 + j
            result, alpha, model = fold(x, y, i)
            for m, v in result.items():
                scores[m].loc[ensemble.index[j : j + BLOCK], ticker] = v
            weights.append(importance(model, x[i : i + BLOCK], y[i : i + BLOCK], 100 * n + j))
            blocks.append(
                {
                    "Through": str(days[j + BLOCK - 1].date()),
                    "Alpha": alpha,
                    **{m: float(np.mean((v - y[i : i + BLOCK]) ** 2)) for m, v in result.items()},
                }
            )
        assets[ticker] = {
            "importance": dict(zip(frame.columns, np.mean(weights, axis=0))),
            "blocks": blocks,
        }
    regime = np.where(frame["SPY above MA50"].iloc[-N - 1 : -1], "Above MA50", "At or below MA50")
    volatility = np.where(frame["High SPY volatility"].iloc[-N - 1 : -1], "High vol", "Normal vol")
    regimes = pd.Series([a + " · " + b for a, b in zip(regime, volatility)], index=ensemble.index)
    for ticker in ["All securities", *TICKERS]:
        names = TICKERS if ticker == "All securities" else [ticker]
        entry = assets.setdefault(ticker, {})
        if len(names) > 1:
            entry["importance"] = {
                k: np.mean([assets[t]["importance"][k] for t in TICKERS]) for k in frame.columns
            }
            entry["blocks"] = [
                {
                    "Through": assets["SPY"]["blocks"][j]["Through"],
                    **{
                        m: np.mean([assets[t]["blocks"][j][m] for t in TICKERS])
                        for m in VARIANTS
                        if m != "Phase 23 ensemble"
                    },
                }
                for j in range(N // BLOCK)
            ]
        entry["scores"] = {}
        for group in ["All sessions", *sorted(regimes.unique())]:
            dates = ensemble.index if group == "All sessions" else regimes.index[regimes == group]
            entry["scores"][group] = {
                m: summarize(
                    truth.loc[dates, names].to_numpy().ravel(),
                    s.loc[dates, names].to_numpy().ravel(),
                )
                for m, s in scores.items()
            }
    portfolios = {}
    for name, s in scores.items():
        plans = [risk.weights(row, None, "Equal sizing") for _, row in s.iterrows()]
        summary = risk.simulate(days, plans, bars, 0)
        gross = round(summary["End"] - risk.START + summary["Fees"], 2)
        gaps = []
        intraday = []
        for i, plan in enumerate(plans):
            if summary["Halted"] and str(days[i].date()) > summary["Halted"]:
                break
            for t in plan:
                bar = bars[t].loc[days[i]]
                day = bar.close / bar.open
                gaps.append((prices[t].loc[days[i]] / prices[t].loc[ensemble.index[i]]) / day - 1)
                intraday.append(day - 1)
        portfolios[name] = {
            "Gross USD": gross,
            "Fees USD": summary["Fees"],
            "Net USD": round(summary["End"] - risk.START, 2),
            "Trades": summary["Trades"],
            "Avg overnight": np.mean(gaps) if gaps else None,
            "Avg intraday": np.mean(intraday) if intraday else None,
            "Halt": summary["Halted"],
        }
    REPORT.write_text(
        json.dumps(
            dict(
                start=str(days[0].date()),
                end=str(days[-1].date()),
                assets=assets,
                portfolios=portfolios,
            ),
            allow_nan=False,
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    build()
