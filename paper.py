"""Local, virtual dollar accounting only. No broker integration."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
TICKERS = "SPY QQQ AAPL MSFT NVDA GLD TLT".split()
FEE, CAP, INVESTED, STOP = 0.0005, 0.30, 0.95, 0.10
STEP, WINDOW = 63, 756
HOME = Path.home() / "Library" / "Application Support" / "QuantLab12"
DB = HOME / "virtual_account.sqlite3"
ET = ZoneInfo("America/New_York")


def parse(raw, ticker, cutoff):
    result = json.loads(raw)["chart"]["result"][0]
    if result["meta"]["symbol"] != ticker or result["meta"]["currency"] != "USD":
        raise ValueError("Wrong symbol or currency for " + ticker)
    dates = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert(ET)
        .tz_localize(None)
        .normalize()
    )
    s = pd.Series(
        result["indicators"]["adjclose"][0]["adjclose"], index=dates, name=ticker, dtype=float
    )
    return s[s.index <= pd.Timestamp(cutoff)]


def validate(p):
    if (
        list(p.columns) != TICKERS
        or len(p) <= WINDOW
        or p.index.has_duplicates
        or not p.index.is_monotonic_increasing
        or not np.isfinite(p.values).all()
        or (p.values <= 0).any()
        or p.index.to_series().diff().max() > pd.Timedelta(days=5)
    ):
        raise ValueError("Incomplete or mismatched closing prices. Retry after feeds settle.")
    return p


def session_bars(raw, index):
    """Open and close from one provider response, on a common price basis."""
    result = json.loads(raw)["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    return (
        pd.DataFrame({k: quote[k] for k in ("open", "close")}, dtype=float)
        .iloc[: len(index)]
        .set_axis(index)
    )


def download(with_bars=False):
    now = datetime.now(ET)
    cutoff = now.date() if now.hour >= 17 else now.date() - timedelta(days=1)

    def fetch(t):
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=5y&interval=1d"
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25) as f:
            raw = f.read()
            close = parse(raw, t, cutoff)
            return close, session_bars(raw, close.index) if with_bars else None

    with ThreadPoolExecutor(3) as pool:
        series, bars = zip(*pool.map(fetch, TICKERS))
        p = validate(pd.concat(series, axis=1))
    if (cutoff - p.index[-1].date()).days > 4:
        raise ValueError("Feed is stale. No account changes made.")
    return (p, dict(zip(TICKERS, bars))) if with_bars else p


def target(history):
    """Estimate only from closes available on the signal date."""
    cov = history.tail(WINDOW + 1).pct_change().dropna().cov().values * 252
    fit = minimize(
        lambda w: w @ cov @ w,
        np.full(7, INVESTED / 7),
        method="SLSQP",
        bounds=[(0, CAP)] * 7,
        constraints={"type": "eq", "fun": lambda w: w.sum() - INVESTED},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not fit.success or abs(fit.x.sum() - INVESTED) > 1e-7:
        raise ValueError("Allocation failed. Check input history.")
    return fit.x.clip(0, CAP).tolist()


def initialize(p, capital):
    validate(p)
    if not 100 <= capital <= 100000000:
        raise ValueError("Invalid starting balance")
    day = str(p.index[-1].date())
    return dict(
        capital=capital,
        cash=capital,
        values=[0.0] * 7,
        peak=capital,
        halted=False,
        pending=target(p),
        reason="Initial allocation",
        orders=[],
        daily=[
            dict(
                Date=day, Equity=capital, Cash=capital, PnL=0.0, Fees=0.0, Drawdown=0.0, SPY=capital
            )
        ],
    )


def advance(s, p):
    """Mark existing positions first, then execute the prior close's target."""
    validate(p)
    last = pd.Timestamp(s["daily"][-1]["Date"])
    if last not in p.index:
        raise ValueError("Last account close missing from feed. Account preserved.")
    for i in range(p.index.get_loc(last) + 1, len(p)):
        date = str(p.index[i].date())
        prev = s["daily"][-1]
        ratios = p.iloc[i].values / p.iloc[i - 1].values
        values = np.array(s["values"]) * ratios
        before = float(s["cash"] + values.sum())
        fee = 0.0
        if s["pending"] is not None:
            w = np.array(s["pending"])
            for _ in range(10):
                fee = float(FEE * np.abs((before - fee) * w - values).sum())
            new = (before - fee) * w
            for ticker, change in zip(TICKERS, new - values):
                if abs(change) > 1e-8:
                    s["orders"].append(
                        dict(
                            Signal=prev["Date"],
                            Fill=date,
                            Asset=ticker,
                            Side="BUY" if change > 0 else "SELL",
                            USD=float(abs(change)),
                            Fee=float(abs(change) * FEE),
                            Reason=s["reason"],
                        )
                    )
            values = new
            s["cash"] = float(before - fee - values.sum())
            s["pending"] = None
        equity = before - fee
        s["values"] = values.tolist()
        s["peak"] = max(s["peak"], equity)
        dd = equity / s["peak"] - 1
        # The benchmark also buys at the first eligible close.
        spy = s["capital"] / (1 + FEE) if len(s["daily"]) == 1 else float(prev["SPY"] * ratios[0])
        s["daily"].append(
            dict(
                Date=date,
                Equity=equity,
                Cash=s["cash"],
                PnL=equity - prev["Equity"],
                Fees=fee,
                Drawdown=dd,
                SPY=spy,
            )
        )
        if not s["halted"] and dd <= -STOP:
            s.update(halted=True, pending=[0.0] * 7, reason="Drawdown exit")
        elif not s["halted"] and (len(s["daily"]) - 1) % STEP == 0:
            s.update(pending=target(p.iloc[: i + 1]), reason="Scheduled rebalance")
    return s


def account(p=None, capital=None, path=DB):
    """One transaction per refresh. A repeated date cannot create duplicate orders."""
    if p is None and not path.exists():
        return None
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS ledger (id INTEGER PRIMARY KEY, state TEXT)")
            row = db.execute("SELECT state FROM ledger WHERE id=1").fetchone()
            s = json.loads(row[0]) if row else None
            if p is not None:
                s = advance(s, p) if s else initialize(p, capital)
                db.execute(
                    "INSERT OR REPLACE INTO ledger VALUES(1,?)", (json.dumps(s, allow_nan=False),)
                )
            return s
    finally:
        db.close()


def replay(capital=10000, steps=100):
    p = pd.read_csv(ROOT / "data/replay.csv", index_col=0, parse_dates=[0])
    start = len(p) - 101
    return advance(initialize(p.iloc[: start + 1], capital), p.iloc[: start + steps + 1])


if __name__ == "__main__":
    if account() is None:
        raise SystemExit("Start a virtual account in the dashboard first.")
    print(account(download())["daily"][-1])
