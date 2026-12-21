"""Rebuild the historical risk study independently of the paper ledger."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

import paper
from forward import calendar
from research.direction import BLOCK, MODELS, TICKERS, N, features, predict
from simulation import CUTOFF, FEE, GROSS, LIMIT, START, STOP

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data/risk_inputs"
REPORT = ROOT / "reports/risk_study.json"
RULES = ["Equal sizing", "Volatility cap", "Correlation cap", "Both caps"]
STOPS = [0, 1, 2, 3]


def load():
    now = datetime.now(paper.ET)
    cutoff = now.date() if now.hour >= 17 else now.date() - timedelta(days=1)
    CACHE.mkdir(parents=True, exist_ok=True)

    def fetch(t):
        path = CACHE / (t + ".json")
        if not path.exists():
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=5y&interval=1d"
            with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as resp:
                raw = resp.read()
            paper.parse(raw, t, cutoff)
            path.write_bytes(raw)
        raw = path.read_bytes()
        s = paper.parse(raw, t, cutoff)
        r = json.loads(raw)["chart"]["result"][0]
        idx = (
            pd.to_datetime(r["timestamp"], unit="s", utc=True)
            .tz_convert(paper.ET)
            .tz_localize(None)
            .normalize()
        )
        q = r["indicators"]["quote"][0]
        bars = pd.DataFrame(
            {k: q[k] for k in ["open", "low", "close"]}, index=idx, dtype=float
        ).loc[s.index]
        if (
            not np.isfinite(bars).all().all()
            or (bars <= 0).any().any()
            or (bars.low > bars[["open", "close"]].min(axis=1) + 1e-5).any()
        ):
            raise ValueError("Invalid intraday bars for " + t)
        return s, bars

    with ThreadPoolExecutor(3) as pool:
        series, bars = zip(*pool.map(fetch, TICKERS))
    prices = paper.validate(pd.concat(series, axis=1))
    if not prices.index.equals(calendar().sessions_in_range(prices.index[0], prices.index[-1])):
        raise ValueError("Unexpected trading calendar")
    return prices, dict(zip(TICKERS, bars))


def probabilities(prices):
    result = {}
    for t in TICKERS:
        x, y = features(prices[t])
        end = len(x) - 1
        preds = pd.concat([predict(x, y, i, i + BLOCK) for i in range(end - N, end, BLOCK)])
        result[t] = preds[MODELS].mean(axis=1)
    scores = pd.DataFrame(result)
    if not scores.index.equals(prices.index[-N - 1 : -1]) or scores.isna().any().any():
        raise ValueError("Misaligned probabilities")
    return scores


def weights(scores, history, rule):
    picks = scores[scores >= CUTOFF].index.tolist()
    if not picks:
        return {}
    w = dict.fromkeys(picks, min(LIMIT, GROSS / len(picks)))
    if rule in ("Volatility cap", "Both caps"):
        vol = history[picks].tail(20).std() * math.sqrt(252)
        for t in picks:
            w[t] *= min(1, 0.20 / max(vol[t], 1e-9))
    if rule in ("Correlation cap", "Both caps"):
        corr = history[picks].tail(60).corr()
        remaining = set(picks)
        while remaining:
            group = {min(remaining)}
            while True:
                larger = group | {t for t in remaining if any(corr.at[t, u] >= 0.70 for u in group)}
                if larger == group:
                    break
                group = larger
            factor = min(1, 0.30 / sum(w[t] for t in sorted(group)))
            for t in group:
                w[t] *= factor
            remaining -= group
    return w


def fill(amount, bar, stop):
    hit = bool(stop and bar.low <= bar.open * (1 - stop / 100))
    multiple = 1 - stop / 100 - 0.001 if hit else bar.close / bar.open
    proceeds = round(float(amount * multiple), 2)
    fees = round(round(amount * FEE, 2) + round(proceeds * FEE, 2), 2)
    return round(proceeds - amount - fees, 2), fees, int(hit)


def simulate(days, plans, bars, stop):
    balance = peak = START
    halted = None
    trades = hits = 0
    fees = 0.0
    series = []
    for day, plan in zip(days, plans, strict=True):
        prev = balance
        invested = 0.0
        if halted is None:
            for t, weight in plan.items():
                amount = math.floor(prev * weight * 100) / 100
                pnl, cost, hit = fill(amount, bars[t].loc[day], stop)
                invested += amount
                balance = round(balance + pnl, 2)
                fees += cost
                trades += 1
                hits += hit
        peak = max(balance, peak)
        if halted is None and balance <= peak * (1 - STOP):
            halted = str(day.date())
        series.append((balance, balance / prev - 1, balance / peak - 1, invested / prev))
    frame = pd.DataFrame(series, index=days, columns=["Equity", "Return", "Drawdown", "Exposure"])
    daily = frame.Return
    sigma = daily.std()
    month = frame.groupby(days.to_period("M")).agg({"Equity": "last", "Drawdown": "min"})
    return dict(
        End=balance,
        Net=balance / START - 1,
        Drawdown=frame.Drawdown.min(),
        Volatility=sigma * math.sqrt(252),
        Sharpe=daily.mean() / sigma * math.sqrt(252) if sigma > 1e-12 else None,
        Fees=round(fees, 2),
        Trades=trades,
        Stops=hits,
        Exposure=frame.Exposure.mean(),
        Halted=halted,
        Equity=month.Equity.tolist(),
        Worst=month.Drawdown.round(8).tolist(),
    )


def build(prices, bars, scores):
    days = prices.index[-N:]
    returns = prices.pct_change(fill_method=None)
    results = []
    for rule in RULES:
        plans = [weights(row, returns.loc[:date].tail(60), rule) for date, row in scores.iterrows()]
        for stop in STOPS:
            results.append(dict(Rule=rule, Stop=stop, **simulate(days, plans, bars, stop)))
    payload = dict(
        Start=str(days[0].date()),
        End=str(days[-1].date()),
        Sessions=len(days),
        Months=days.to_period("M").unique().astype(str).tolist(),
        Results=results,
    )
    REPORT.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    prices, bars = load()
    build(prices, bars, probabilities(prices))
