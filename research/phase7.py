"""Cross-asset tests with aligned trading dates."""

import json
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import phase4
import phase6

ROOT = Path(__file__).resolve().parents[1] / "data"
TICKERS = "SPY QQQ AAPL MSFT NVDA GLD TLT".split()
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?period1=1481500800&period2=1797033600&interval=1d"


def validate(s, dates):
    if not s.index.equals(dates) or not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError(
            f"{s.name}: expected one positive adjusted close on each of the 2514 reference dates."
        )
    return s


def parse(raw, ticker, dates):
    result = json.loads(raw)["chart"]["result"][0]
    if result["meta"]["symbol"] != ticker or result["meta"]["currency"] != "USD":
        raise ValueError(f"Unexpected symbol or currency for {ticker}")
    idx = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )
    prices = result["indicators"]["adjclose"][0]["adjclose"]
    return validate(pd.Series(prices, index=idx, name=ticker, dtype=float), dates)


def load(ticker, dates, folder):
    cache = folder / "phase7_prices"
    cache.mkdir(exist_ok=True)
    file = cache / f"{ticker}.csv"
    if file.exists():
        return validate(
            pd.read_csv(file, index_col=0, parse_dates=[0], float_precision="round_trip")[
                "Adj Close"
            ].rename(ticker),
            dates,
        )
    print("Downloading", ticker, flush=True)
    request = Request(URL.format(ticker), headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=40) as response:
        s = parse(response.read(), ticker, dates)
    s.rename("Adj Close").to_csv(file, index_label="Date")
    return s


def evaluate(p):
    # Freeze the original depth, leaf size, feature set and three refit dates.
    x = phase4.features(p)
    r = p.shift(-2) / p.shift(-1) - 1
    test = np.arange(int(0.70 * len(p)), len(p) - 2)
    blocks = np.array_split(test, 3)
    probs = np.concatenate([phase6.predict(x, r, b, ("all", 4, 40)) for b in blocks])
    frame = pd.DataFrame(
        {
            "Signal": p.index[test],
            "Entry": p.index[test + 1],
            "End": p.index[test + 2],
            "Return": r.iloc[test].values,
            "Probability": probs,
            "Ticker": p.name,
        }
    )
    stats = []
    for name, hold in [("Buy and hold", 0), ("Original tree", 1), ("Five sessions", 5)]:
        # Apply the rule continuously so a refit never resets a holding period.
        pos = np.ones(len(test), dtype=int) if not hold else phase6.positions(probs, 0, hold)[0]
        factors, orders = phase6.growth(pos, frame.Return.values, 0.0005)
        wealth = factors.cumprod()
        frame[name + " position"] = pos
        frame[name + " wealth"] = wealth
        draw = wealth / np.maximum.accumulate(np.r_[1, wealth])[1:] - 1
        stats.append(
            [
                p.name,
                name,
                orders,
                pos.mean(),
                wealth[-1] - 1,
                draw.min(),
                *[a.prod() - 1 for a in np.array_split(factors, 3)],
            ]
        )
    return frame, stats


def run(folder=ROOT):
    dates = pd.read_csv(folder / "indicators.csv", parse_dates=["Date"]).Date
    dates = pd.DatetimeIndex(dates[dates.between("2016-12-12", "2026-12-11")])
    if len(dates) != 2514 or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError(
            "Use the original Phase 2 indicators.csv for the fixed reference calendar."
        )
    frames, rows = [], []
    for t in TICKERS:
        frame, stats = evaluate(load(t, dates, folder))
        frames.append(frame)
        rows.extend(stats)
    out = folder / "phase7_results"
    out.mkdir(exist_ok=True)
    scores = pd.DataFrame(
        rows,
        columns=[
            "Ticker",
            "Strategy",
            "Orders",
            "Exposure",
            "Net",
            "Drawdown",
            "Block1",
            "Block2",
            "Block3",
        ],
    )
    scores.to_csv(out / "scores.csv", index=False)
    pd.concat(frames).to_csv(out / "daily.csv", index=False)
    net = scores.pivot(index="Ticker", columns="Strategy", values="Net").loc[
        TICKERS, ["Buy and hold", "Original tree", "Five sessions"]
    ]
    net["Gap"] = net["Five sessions"] - net["Buy and hold"]
    net.to_csv(out / "comparison.csv")
    print(net.to_string(float_format=lambda v: f"{v:+.2%}"))
    print("Five-session wins over buy and hold:", (net.Gap > 0).sum(), "of", len(net))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.7), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(left=0.08, right=0.95, wspace=0.24, top=0.79, bottom=0.19)
    (net.iloc[:, :3] * 100).plot.barh(
        ax=a, color=["#233f62", "#98b8cb", "#008275"], width=0.78, legend=False
    )
    gap = net.Gap * 100
    bars = b.barh(TICKERS, gap, color=np.where(gap > 0, "#008275", "#b84928"), height=0.52)
    b.bar_label(bars, labels=[f"{v:+.1f}" for v in gap], padding=5)
    b.margins(x=0.22)
    for ax, title in [
        (a, "Cumulative net return (%)"),
        (b, "Five sessions minus buy and hold (pp)"),
    ]:
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.set_ylabel("")
        ax.invert_yaxis()
        ax.axvline(0, color="#536070", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Five-session hold across seven assets", fontsize=18, weight="bold", y=0.98)
    fig.text(
        0.5,
        0.89,
        "11 Dec 2023 – 11 Dec 2026   |   Adjusted closes   |   0.05% per order   |   USD",
        ha="center",
    )
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(out / "comparison.png", dpi=160)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    run()
