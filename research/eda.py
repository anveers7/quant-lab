"""Explore prices and compare the original equity curves."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "data"
NAVY, BLUE, GREEN, GOLD = "#142d47", "#3266ba", "#00786b", "#b35419"


def analyze(folder=ROOT, output=ROOT):
    market = pd.read_csv(folder / "indicators.csv", index_col="Date", parse_dates=["Date"])
    test = pd.read_csv(
        folder / "historical_results.csv", parse_dates=["Entry close date", "End date"]
    )
    if not market.index.is_monotonic_increasing or not test["End date"].is_monotonic_increasing:
        raise ValueError("Run historical.py again to restore chronological order.")
    if (
        not market.loc[test["End date"], "Daily return"]
        .reset_index(drop=True)
        .sub(test["Asset return"])
        .abs()
        .lt(1e-9)
        .all()
    ):
        raise ValueError("The files do not match. Run historical.py again.")

    # Include the starting dollar so the first loss counts in drawdown.
    wealth = test.set_index("End date").filter(regex=" wealth$")
    wealth.columns = wealth.columns.str.removesuffix(" wealth")
    wealth.loc[test["Entry close date"].iloc[0]] = 1
    wealth = wealth.sort_index()
    drawdown = wealth / wealth.cummax() - 1
    cash = test.loc[test["ML position"] == 0, ["Entry close date", "End date", "Asset return"]]
    print("Intervals in cash (logistic regression) and corresponding market returns")
    print(cash.to_string(index=False, formatters={"Asset return": "{:+.3%}".format}))
    print("Invested", int(test["ML position"].sum()), "of", len(test), "intervals")
    print("Always-up accuracy:", f"{(test['Asset return'] > 0).mean():.2%}")
    print("Model accuracy:", f"{((test['P(up)'] > 0.5) == (test['Asset return'] > 0)).mean():.2%}")

    fig, ax = plt.subplots(3, 2, figsize=(14, 12))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.87, bottom=0.085, hspace=0.52, wspace=0.19)
    fig.patch.set_facecolor("#f4f7fa")
    fig.text(
        0.075,
        0.948,
        "S&P 500   /   Market and strategy review",
        fontsize=23,
        weight="bold",
        color=NAVY,
    )
    fig.text(
        0.075,
        0.914,
        f"History   {market.index[0]:%d %b %Y} – {market.index[-1]:%d %b %Y}       •       Test   {wealth.index[0]:%d %b %Y} – {wealth.index[-1]:%d %b %Y}       •       Logistic regression invested {test['ML position'].mean():.2%} of the time",
        color=NAVY,
        fontsize=12,
    )
    a, b, c, d, e, f = ax.flat
    for panel, title in zip(
        ax.flat,
        [
            "Daily close  ·  index points",
            "Moving averages  ·  last 252 sessions",
            "Daily returns  ·  session count",
            "20-day volatility  ·  annualized",
            "Growth of $10,000  ·  test period",
            "Decline from previous peak  ·  test period",
        ],
    ):
        panel.set_title(title, loc="left", pad=12, color=NAVY, fontsize=13, weight="bold")
        panel.spines[:].set_visible(False)
        panel.grid(axis="y", color="#dee7ef")
        panel.set_axisbelow(True)
        panel.tick_params(length=0, pad=6, labelsize=9, colors=NAVY)
        panel.margins(x=0.02)
    a.plot(market.index, market.Close, color=BLUE, lw=1.3)
    recent = market.tail(252)
    for name, color in zip(["Close", "MA20", "MA50"], [NAVY, GREEN, GOLD]):
        b.plot(recent.index, recent[name], label=name, color=color, lw=1.5)
    b.legend(frameon=False, ncol=3, fontsize=9)
    b.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(interval=2))
    b.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %y"))
    c.hist(market["Daily return"].dropna(), bins=100, color=BLUE)
    c.set_yscale("log")
    c.set_title("Daily returns  ·  session count (log scale)", loc="left")
    c.xaxis.set_major_formatter(PercentFormatter(1, 0))
    d.plot(market.index, market["Annualized volatility 20d"], color=GREEN, lw=1.2)
    for panel in (d, f):
        panel.yaxis.set_major_formatter(PercentFormatter(1, 0))
    for name, color in zip(wealth, [BLUE, GOLD, GREEN]):
        e.plot(
            wealth.index,
            wealth[name] * 10000,
            color=color,
            label=f"{name}   {wealth[name].iloc[-1] - 1:+.2%}",
            lw=1.5,
        )
        f.plot(
            drawdown.index,
            drawdown[name],
            color=color,
            label=f"{name}   {drawdown[name].min():.2%}",
            lw=1.3,
        )
    e.yaxis.set_major_formatter("${x:,.0f}")
    for panel in (e, f):
        panel.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %y"))
        panel.legend(frameon=True, fontsize=8, loc="upper left" if panel == e else "lower left")
    fig.text(
        0.075,
        0.025,
        "Source: FRED SP500 price index, excluding dividends.   •   Phase 2 backtest includes trading costs.   •   Overlapping lines indicate similar results.",
        fontsize=10,
        color=NAVY,
    )
    fig.savefig(output / "strategy_review.png", dpi=160)
    plt.show()


if __name__ == "__main__":
    analyze()
