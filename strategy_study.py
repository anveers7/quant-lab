"""Historical turnover experiment. No paper ledger or order interface."""

import math
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from research.direction import BLOCK, MODELS, TICKERS, N, features, predict
from risk_study import load
from simulation import FEE, GROSS, LIMIT, START, STOP

REPORT = Path(__file__).parent / "reports/strategies.csv"
SETTINGS = list(product((55, 58, 60), (1, 3, 5), (False, True), (-1, 0, 10)))
WARM = 252


def signals(prices):
    estimates = []
    for t in TICKERS:
        x, y = features(prices[t])
        end = len(x) - 1
        start = end - N - WARM
        if start < 252:
            raise ValueError("Missing validation history")
        preds = pd.concat([predict(x, y, i, i + BLOCK) for i in range(start, end, BLOCK)])
        if not preds.index.equals(prices.index[-N - WARM - 1 : -1]):
            raise ValueError("Unaligned forecast dates")
        estimates.append(preds[MODELS].to_numpy())
    return np.stack(estimates, axis=1)


def returns(prices, bars):
    # Convert the session open onto the same adjusted basis as the close.
    adj = prices[TICKERS].iloc[-N - WARM :].to_numpy()
    factor = np.column_stack([(bars[t].close / bars[t].open).iloc[-N - WARM :] for t in TICKERS])
    return adj, adj / factor, factor


def expected_net(scores, close, opening, h):
    """Only training trades exiting strictly before the proposed entry are observed."""
    edge = np.full_like(scores, np.nan, dtype=float)
    for i in range(WARM, len(scores)):
        past = scores[i - WARM : i - h + 1]
        realized = close[i - WARM + h - 1 : i] / opening[i - WARM : i - h + 1]
        known = realized * (1 - FEE) - (1 + FEE)
        for t in range(scores.shape[1]):
            similar = np.abs(past[:, t] - scores[i, t]) <= 0.025
            if similar.sum() >= 15:
                edge[i, t] = known[similar, t].mean()
    return edge[WARM:]


def eligible(models, threshold, unanimous, minimum, edge):
    ok = models.mean(axis=2) >= threshold / 100
    if unanimous:
        ok &= (models > 0.50).all(axis=2)
    if minimum >= 0:
        ok &= edge >= minimum / 10000
    return ok


def replay(days, allowed, close, opening, factor, h):
    cash = peak = START
    book = {}
    fees = exposure = 0.0
    count = 0
    halted = None
    worst = 0.0
    daily = []
    prev = START
    exit_day = -1
    for i, day in enumerate(days):
        if not book and not halted and i + h <= len(days):
            picks = np.flatnonzero(allowed[i])
            weight = min(LIMIT, GROSS / max(1, len(picks)))
            amount = math.floor(cash * weight * 100) / 100
            for j in picks:
                cost = round(amount * FEE, 2)
                book[j] = (i, amount)
                cash = round(cash - amount - cost, 2)
                fees += cost
                count += 1
            exit_day = i + h - 1
        value = 0.0
        for j, (entry, amount) in list(book.items()):
            opening_value = amount * opening[i, j] / opening[entry, j]
            if not halted:
                exposure += opening_value / prev
            multiple = factor[i, j] if entry == i else close[i, j] / opening[entry, j]
            mark = round(float(amount * multiple), 2)
            if halted or i == exit_day:
                proceeds = round(float(opening_value), 2) if halted else mark
                cost = round(proceeds * FEE, 2)
                cash = round(cash + proceeds - cost, 2)
                fees += cost
                del book[j]
            else:
                value += mark
        equity = round(cash + value, 2)
        daily.append(equity / prev - 1)
        prev = equity
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1)
        if not halted and equity <= peak * (1 - STOP):
            halted = str(day.date())
    if book:
        raise ValueError("Unclosed positions")
    sigma = np.std(daily, ddof=1)
    return dict(
        Trades=count,
        Fees=round(fees, 2),
        Gross=round(cash - START + fees, 2),
        Net=cash / START - 1,
        Drawdown=worst,
        Exposure=exposure / len(days),
        Sharpe=np.mean(daily) / sigma * np.sqrt(252) if sigma > 1e-12 else None,
        Halt=halted,
    )


def select_rule(first):
    pool = first[first.Trades >= 30]
    if pool.empty:
        raise ValueError("No eligible rule")
    return int(
        pool.sort_values(["Net", "Drawdown", "ID"], ascending=[False, False, True]).iloc[0].ID
    )


def build():
    prices, bars = load()
    models = signals(prices)
    adj, opens, ratio = returns(prices, bars)
    edges = {h: expected_net(models.mean(axis=2), adj, opens, h) for h in (1, 3, 5)}
    days = prices.index[-N:]
    results = []
    for label, sl in [
        ("Selection", slice(0, 252)),
        ("Evaluation", slice(252, 504)),
        ("Full", slice(0, 504)),
    ]:
        if label == "Evaluation":
            selected = select_rule(pd.DataFrame(results))
        for k, (threshold, h, vote, minimum) in enumerate(SETTINGS):
            ok = eligible(models[WARM:], threshold, vote, minimum, edges[h])
            stats = replay(days[sl], ok[sl], adj[WARM:][sl], opens[WARM:][sl], ratio[WARM:][sl], h)
            results.append(
                dict(
                    ID=k,
                    Window=label,
                    Start=days[sl][0].date(),
                    End=days[sl][-1].date(),
                    Threshold=threshold,
                    Hold=h,
                    Unanimous=vote,
                    MinBP=minimum,
                    **stats,
                )
            )
    table = pd.DataFrame(results)
    table["Selected"] = table.ID == selected
    table.to_csv(REPORT, index=False, float_format="%.9f")


if __name__ == "__main__":
    build()
