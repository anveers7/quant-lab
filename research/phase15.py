"""Phase 15 | Walk-forward pairs research on adjusted closing prices."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller, coint
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1] / "data"
ASSETS = "SPY QQQ AAPL MSFT NVDA GLD TLT".split()
WINDOW, FEE, BORROW = 756, 0.0005, 0.02
ENTRY, EXIT, STOP, MAX_DAYS = 2.0, 0.5, 4.0, 40


def prices():
    p = pd.DataFrame(
        {
            t: pd.read_csv(ROOT / "phase7_prices" / f"{t}.csv", index_col="Date", parse_dates=[0])[
                "Adj Close"
            ]
            for t in ASSETS
        }
    )
    if (
        len(p) != 2514
        or not p.index.is_unique
        or not p.index.is_monotonic_increasing
        or not np.isfinite(p).all().all()
        or (p <= 0).any().any()
    ):
        raise ValueError("Expected 2,514 common positive adjusted closes.")
    return p


def screen(history, block):
    """One regression direction per pair, fixed by ASSETS order."""
    logs = np.log(history)
    corr = history.pct_change().corr()
    rows = []
    for a, b in combinations(ASSETS, 2):
        y, x = logs[a].values, logs[b].values
        beta, alpha = np.polyfit(x, y, 1)
        spread = y - alpha - beta * x
        # Engle-Granger uses critical values for estimated residuals.
        stat, pval, _ = coint(y, x, trend="c", maxlag=10, autolag="bic")
        adf = adfuller(spread, result_object=False, regression="n", maxlag=10, autolag="bic")
        phi = np.polyfit(spread[:-1], spread[1:], 1)[0]
        half = np.log(0.5) / np.log(phi) if 0 < phi < 1 else np.nan
        rows.append(
            [
                block,
                history.index[0],
                history.index[-1],
                a,
                b,
                corr.loc[a, b],
                alpha,
                beta,
                adf[0],
                adf[2],
                pval,
                phi,
                half,
            ]
        )
    table = pd.DataFrame(
        rows,
        columns=[
            "Block",
            "Start",
            "Training end",
            "A",
            "B",
            "Correlation",
            "Alpha",
            "Beta",
            "ADF statistic",
            "ADF lags",
            "EG p",
            "Phi",
            "Half life",
        ],
    )
    table["Holm p"] = multipletests(table["EG p"], method="holm")[1]
    table["Eligible"] = (table["Holm p"] < 0.05 / 3) & (table.Beta > 0)
    return table.sort_values("EG p").reset_index(drop=True)


def simulate(p, block, pair, capital, fee=FEE, borrow=BORROW):
    """Open fixed adjusted units at next close. Charge both legs on entry and exit."""
    a, b = pair.A, pair.B
    beta = pair.Beta
    spread = np.log(p[a]) - pair.Alpha - beta * np.log(p[b])
    history = spread.shift().rolling(63)
    z = (spread - history.mean()) / history.std()
    px = p[[a, b]].values
    wealth = capital
    units = np.zeros(2)
    side = age = 0
    trade = {}
    daily, ledger = [], []
    for i in block:
        value = z.iloc[i]
        start = wealth
        fees = 0.0
        price = px[i + 1]
        reason = ""
        if side:
            if abs(value) >= STOP:
                reason = "Stop"
            elif side * value >= -EXIT:
                reason = "Convergence"
            elif age >= MAX_DAYS:
                reason = "Time"
            if reason:
                fees = fee * np.abs(units * price).sum()
                wealth -= fees
                trade.update(
                    Exit=p.index[i + 1],
                    Reason=reason,
                    Days=age,
                    ExitFee=fees,
                    PnL=wealth - trade["StartEquity"],
                )
                ledger.append(trade)
                side = age = 0
                units = np.zeros(2)
        elif ENTRY <= abs(value) < STOP:
            side = -int(np.sign(value))
            dollars = wealth / (1 + fee) * side * np.array([1.0, -beta]) / (1 + beta)
            units = dollars / price
            fees = fee * np.abs(dollars).sum()
            trade = dict(
                Pair=a + "/" + b,
                Signal=p.index[i],
                Entry=p.index[i + 1],
                Z=value,
                A_USD=dollars[0],
                B_USD=dollars[1],
                StartEquity=wealth,
                EntryFee=fees,
                Borrow=0.0,
            )
            wealth -= fees
        active = side
        short = np.maximum(-units * price, 0).sum()
        financing = short * borrow * (p.index[i + 2] - p.index[i + 1]).days / 365
        pnl = units @ (px[i + 2] - price)
        wealth += pnl - financing
        if side:
            age += 1
            trade["Borrow"] += financing
            if i == block[-1]:
                closing = fee * np.abs(units * px[i + 2]).sum()
                fees += closing
                wealth -= closing
                trade.update(
                    Exit=p.index[i + 2],
                    Reason="Block end",
                    Days=age,
                    ExitFee=closing,
                    PnL=wealth - trade["StartEquity"],
                )
                ledger.append(trade)
        if wealth <= 0:
            raise ValueError("Portfolio equity exhausted")
        daily.append(
            [
                p.index[i],
                p.index[i + 1],
                p.index[i + 2],
                a + "/" + b,
                spread.iloc[i],
                value,
                active,
                pnl,
                fees,
                financing,
                wealth,
                wealth / start - 1,
            ]
        )
    return pd.DataFrame(
        daily,
        columns=[
            "Signal",
            "Entry close",
            "End",
            "Pair",
            "Spread",
            "Z",
            "Side",
            "Gross PnL",
            "Fees",
            "Borrow",
            "Equity",
            "Net return",
        ],
    ), ledger


def run(p):
    test = np.arange(int(0.70 * len(p)), len(p) - 2)
    tables, days, trades = [], [], []
    cash = demo = 10000.0
    for k, block in enumerate(np.array_split(test, 3), 1):
        start = block[0]
        with threadpool_limits(limits=1):
            results = screen(p.iloc[start - WINDOW : start], k)
        pair = results[results.Beta > 0].iloc[0]
        results["Example"] = results.index == pair.name
        tables.append(results)
        d, ledger = simulate(p, block, pair, demo)
        d["Block"] = k
        d["Qualified"] = bool(pair.Eligible)
        d["Screened equity"] = cash * d.Equity / demo if pair.Eligible else cash
        cash = d["Screened equity"].iloc[-1]
        demo = d.Equity.iloc[-1]
        days.append(d)
        trades.extend(dict(Block=k, Qualified=bool(pair.Eligible), **t) for t in ledger)
    daily = pd.concat(days, ignore_index=True)
    daily["SPY equity"] = 10000 / (1 + FEE) * p.SPY.iloc[test + 2].values / p.SPY.iloc[test[0] + 1]
    metrics = []
    for name, col in [
        ("Screened", "Screened equity"),
        ("Example", "Equity"),
        ("SPY", "SPY equity"),
    ]:
        w = np.r_[10000.0, daily[col]]
        r = w[1:] / w[:-1] - 1
        dd = w / np.maximum.accumulate(w) - 1
        metrics.append([name, w[-1], w[-1] / 10000 - 1, dd.min(), r.std(ddof=1) * np.sqrt(252)])
    return (
        pd.concat(tables, ignore_index=True),
        daily,
        pd.DataFrame(trades),
        pd.DataFrame(metrics, columns=["Strategy", "Final USD", "Net", "Drawdown", "Volatility"]),
    )


def chart(d, folder):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    fig, (a, b) = plt.subplots(2, 1, figsize=(13, 7.6), sharex=True)
    fig.subplots_adjust(top=0.825, bottom=0.14, left=0.10, right=0.96, hspace=0.32)
    fig.text(
        0.10,
        0.935,
        "Pairs trading   /   Screening versus trading the top candidate",
        fontsize=19,
        weight="bold",
        color="#162f44",
    )
    fig.text(
        0.10,
        0.88,
        "11 Dec 2023 – 11 Dec 2026     •     21 pairs per block     •     0.05% per dollar traded     •     2% annual short borrow",
        fontsize=11,
    )
    for k, g in d.groupby("Block"):
        a.plot(g.index, g.Z, color="#325f91", lw=1.15)
        a.text(
            np.mean(g.index),
            1.02,
            g.Pair.iloc[0],
            ha="center",
            transform=a.get_xaxis_transform(),
            weight="bold",
        )
        if k > 1:
            for panel in (a, b):
                panel.axvline(g.index[0], color="#9caeba", ls=":")
    for z in (-2, 2):
        a.axhline(z, ls="--", lw=1, color="#bf5a2a")
    a.axhspan(-0.5, 0.5, color="#c7e6db")
    a.set_ylabel("Spread z-score")
    for col, label, color, ls in [
        ("SPY equity", "SPY comparison", "#70859b", "-"),
        ("Equity", "Example only", "#c45720", "-"),
        ("Screened equity", "Screened strategy", "#00745f", "--"),
    ]:
        b.plot(d.index, d[col], label=label, color=color, ls=ls, lw=2)
    b.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    b.legend(loc="upper left", ncol=3, frameon=False)
    b.set_ylabel("Net account value")
    ticks = np.linspace(0, len(d) - 1, 7).astype(int)
    b.set_xticks(ticks, d.End.iloc[ticks].dt.strftime("%b %Y"))
    for panel in (a, b):
        panel.spines[:].set_visible(False)
        panel.grid(axis="y", alpha=0.2)
        panel.margins(x=0)
    fig.text(
        0.1,
        0.035,
        "Orange dashes mark entry thresholds. Green shading marks the convergence zone. SPY has different market exposure.",
        fontsize=10,
    )
    fig.savefig(folder / "pairs.png", dpi=160)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    folder = ROOT / "pairs"
    folder.mkdir(exist_ok=True)
    t, d, trades, m = run(prices())
    for file, frame in [("screen", t), ("daily", d), ("example_trades", trades), ("metrics", m)]:
        frame.to_csv(folder / (file + ".csv"), index=False)
    print(t[t.Example].round(4).to_string(index=False))
    print(m.round(5).to_string(index=False))
    print("Eligible tests:", t.Eligible.sum(), "| Example round trips:", len(trades))
    print(d[["Gross PnL", "Fees", "Borrow"]].sum())
    chart(d, folder)
