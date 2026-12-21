"""One public simulation, with explicit pre-open plans and no brokerage interface."""

import json
import math
from copy import deepcopy
from pathlib import Path

import pandas as pd

from research.direction import MODELS, TICKERS

FILE = Path(__file__).resolve().parent / "reports/simulation.json"
START = 10000.0
FEE = 0.0005
LIMIT = 0.20
GROSS = 0.80
STOP = 0.10
CUTOFF = 0.55


def initial():
    return {
        "version": 1,
        "capital": START,
        "high": START,
        "halted": False,
        "sessions": [],
        "pending": None,
    }


def plan(rows, equity, halted, now, cal):
    if len(rows) != len(TICKERS) or set(rows.Ticker) != set(TICKERS) or rows.Target.nunique() != 1:
        raise ValueError("Expected one complete forecast batch")
    target = pd.Timestamp(rows.Target.iloc[0])
    issued = pd.to_datetime(rows.IssuedUTC, utc=True)
    previous = cal.previous_session(target)
    if (
        now >= cal.session_open(target)
        or issued.isna().any()
        or (issued > now).any()
        or (issued < cal.session_close(previous)).any()
        or not (rows.AsOf == str(previous.date())).all()
        or rows.Actual.notna().any()
        or not rows[MODELS].apply(lambda col: col.between(0, 1)).all().all()
    ):
        raise ValueError("Plan needs valid probabilities issued before the target opens")
    scores = rows.set_index("Ticker")[MODELS].mean(axis=1)
    picks = [] if halted else sorted(scores[scores >= CUTOFF].index)
    amount = math.floor(equity * min(LIMIT, GROSS / max(len(picks), 1)) * 100) / 100
    return {
        "target": str(target.date()),
        "created": now.isoformat(),
        "scores": scores.round(10).to_dict(),
        "orders": {t: amount for t in picks},
        "halted": halted,
    }


def settle(state, bars, cal):
    pending = state["pending"]
    target = pd.Timestamp(pending["target"])
    if pd.Timestamp(pending["created"]) >= cal.session_open(target):
        raise ValueError("Late plan")
    balance = state["capital"]
    orders = pending["orders"]
    if (
        (state["halted"] and orders)
        or sum(orders.values()) > GROSS * balance + 1e-8
        or any(
            t not in TICKERS or not 0 < cash <= LIMIT * balance + 1e-8 for t, cash in orders.items()
        )
    ):
        raise ValueError("Exposure limit breached")
    trades = []
    for ticker, amount in orders.items():
        opening, closing = bars[ticker].loc[target, ["open", "close"]]
        if not all(math.isfinite(p) and p > 0 for p in (opening, closing)):
            raise ValueError("Invalid session prices")
        proceeds = round(float(amount * closing / opening), 2)
        fees = round(amount * FEE, 2) + round(proceeds * FEE, 2)
        trades.append(
            {
                "Ticker": ticker,
                "Entry USD": amount,
                "Exit USD": proceeds,
                "Fees": round(fees, 2),
                "Net P&L": round(proceeds - amount - fees, 2),
            }
        )
    net = round(sum(t["Net P&L"] for t in trades), 2)
    end = round(balance + net, 2)
    high = max(state["high"], end)
    dd = end / high - 1
    state["sessions"].append(
        {
            **pending,
            "trades": trades,
            "net": net,
            "end": end,
            "drawdown": dd,
            "fees": round(sum(t["Fees"] for t in trades), 2),
        }
    )
    state.update(
        capital=end, high=high, halted=state["halted"] or end <= high * (1 - STOP), pending=None
    )


def advance(old, forecasts, bars, close, now, cal):
    state = deepcopy(old)
    if state["version"] != 1:
        raise ValueError("Unexpected simulation version")
    if state["pending"] and pd.Timestamp(state["pending"]["target"]) <= close:
        settle(state, bars, cal)
    target = cal.next_session(close)
    if state["pending"] or now >= cal.session_open(target):
        return state
    if state["sessions"] and target <= pd.Timestamp(state["sessions"][-1]["target"]):
        raise ValueError("Refusing duplicate or out-of-order session")
    rows = forecasts[forecasts.Target == str(target.date())]
    if not rows.empty:
        state["pending"] = plan(rows, state["capital"], state["halted"], now, cal)
    return state


def prepare(forecasts, bars, close, cal):
    old = json.loads(FILE.read_text()) if FILE.exists() else initial()
    now = pd.Timestamp.now(tz="UTC")
    result = advance(old, forecasts, bars, close, now, cal)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return tmp
