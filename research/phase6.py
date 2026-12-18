"""Nested validation of trading rules."""

from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import phase4
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1] / "data"
CUTOFF = "2026-12-11"  # Keep later data for a separate experiment.
COST = 0.0005
COMPACT = [
    "return_lag_0",
    "momentum_5",
    "momentum_20",
    "volatility_20",
    "ma20_vs_ma50",
    "rsi14",
    "band_position",
]


def positions(prob, band, hold, state=(0, 0)):
    """Track whether invested and how many more intervals must be held."""
    invested, locked = state
    path = []
    for p in prob:
        if not invested and p > 0.5 + band:
            invested, locked = 1, hold
        elif invested and not locked and (p < 0.5 - band or (band == 0 and p == 0.5)):
            invested = 0
        path.append(invested)
        locked = max(0, locked - 1)
    return np.array(path), (invested, locked)


def growth(pos, returns, cost=COST):
    orders = np.abs(np.diff(pos, prepend=0))
    return (1 - cost * orders) * (1 + pos * returns), int(orders.sum())


def predict(x, returns, block, spec):
    group, depth, leaf = spec
    data = x if group == "all" else x[COMPACT]
    train = data.iloc[: block[0] - 2].dropna()
    # Last training signal ends two closes later, before the first new signal.
    assert train.index[-1] < x.index[block[0] - 2]
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=42)
    tree.fit(train, (returns.loc[train.index] > 0).astype(int))
    return tree.predict_proba(data.iloc[block])[:, 1]


def tune(x, returns, start, number):
    # Three contiguous earlier validation periods. Last outcome ends at start-1.
    earlier = np.arange(start - 2 - 3 * 126, start - 2)
    assert earlier[-1] + 2 < start
    records = []
    for spec in product(["all", "compact"], [2, 4], [40, 80]):
        prob = np.concatenate([predict(x, returns, b, spec) for b in np.split(earlier, 3)])
        for band, hold in product([0, 0.05, 0.10], [1, 5, 10]):
            pos, _ = positions(prob, band, hold)
            factors, count = growth(pos, returns.iloc[earlier].to_numpy())
            records.append(
                [number, x.index[earlier[-1] + 2], *spec, band, hold, count, factors.prod() - 1]
            )
    table = pd.DataFrame(
        records,
        columns=[
            "Block",
            "ValidationEnd",
            "Features",
            "Depth",
            "Leaf",
            "Band",
            "Hold",
            "Orders",
            "ValidationNet",
        ],
    )
    return table.sort_values(["ValidationNet", "Orders"], ascending=[False, True], kind="stable")


def run(folder=ROOT):
    p = pd.read_csv(folder / "indicators.csv", index_col="Date", parse_dates=["Date"]).Close
    p = p.loc[p.index <= pd.Timestamp(CUTOFF)]
    if (
        len(p) < 1000
        or not p.index.is_monotonic_increasing
        or not p.index.is_unique
        or not (np.isfinite(p) & (p > 0)).all()
    ):
        raise ValueError("Supply at least 1000 ordered, unique positive closes through the cutoff.")
    x = phase4.features(p)
    returns = p.shift(-2) / p.shift(-1) - 1
    test = np.arange(int(0.7 * len(p)), len(p) - 2)
    daily = pd.DataFrame(index=p.index[test])
    daily.index.name = "Signal"
    daily["Entry"], daily["End"] = p.index[test + 1], p.index[test + 2]
    daily["Return"] = returns.iloc[test]
    grids, choices, state = [], [], (0, 0)
    for i, block in enumerate(np.array_split(test, 3), 1):
        grid = tune(x, returns, block[0], i)
        grids.append(grid)
        best = grid.iloc[0].copy()
        best["FirstSignal"] = p.index[block[0]]
        choices.append(best)
        prob = predict(x, returns, block, (best.Features, best.Depth, best.Leaf))
        pos, state = positions(prob, best.Band, best.Hold, state)
        dates = p.index[block]
        daily.loc[dates, "Block"] = i
        daily.loc[dates, "Tuned probability"] = prob
        daily.loc[dates, "Walk-forward"] = pos
        daily.loc[dates, "Original probability"] = predict(x, returns, block, ("all", 4, 40))

    daily["Buy and hold"] = 1
    fixed = {
        "Original tree": (0, 1),
        "60/40 rule": (0.10, 1),
        "Five-day hold": (0, 5),
        "60/40 + five days": (0.10, 5),
    }
    for name, rule in fixed.items():
        daily[name] = positions(daily["Original probability"], *rule)[0]
    results, sensitivity = [], []
    costs = [0, 1, 2, 5, 10, 20]
    names = ["Buy and hold", *fixed, "Walk-forward"]
    for name in names:
        pos = daily[name].to_numpy(dtype=int)
        r = daily.Return.to_numpy()
        net, orders = growth(pos, r)
        wealth = net.cumprod()
        daily[name + " wealth"] = wealth
        draw = wealth / np.maximum.accumulate(np.r_[1, wealth])[1:] - 1
        curve = [growth(pos, r, bp / 10000)[0].prod() - 1 for bp in costs]
        sensitivity.append(curve)
        results.append(
            [
                orders,
                pos.mean(),
                curve[0],
                wealth[-1] - 1,
                draw.min(),
                *[net[daily.Block == i].prod() - 1 for i in (1, 2, 3)],
            ]
        )
    scores = pd.DataFrame(
        results,
        index=names,
        columns=[
            "Orders",
            "Exposure",
            "Gross",
            "Net",
            "Worst drawdown",
            "Block1",
            "Block2",
            "Block3",
        ],
    )
    fees = pd.DataFrame(sensitivity, index=names, columns=costs)
    out = folder / "phase6_results"
    out.mkdir(exist_ok=True)
    scores.to_csv(out / "scores.csv", index_label="Strategy")
    fees.to_csv(out / "cost_bps.csv", index_label="Strategy")
    pd.concat(grids).to_csv(out / "validation.csv", index=False)
    pd.DataFrame(choices).to_csv(out / "choices.csv", index=False)
    daily.to_csv(out / "daily.csv")
    print(scores.to_string(float_format=lambda v: f"{v:.2%}"))
    print("Saved", out)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.subplots_adjust(top=0.78, bottom=0.24, wspace=0.32)
    for name, col, style in zip(
        names,
        ["#152c46", "#bd521a", "#008171", "#764dac", "#4388b8", "#a62c63"],
        ["-", "-", "-", "--", ":", "-."],
    ):
        a.plot(costs, fees.loc[name] * 100, style, color=col, lw=2, label=name)
        b.plot(daily.End, daily[name + " wealth"] * 10000, style, color=col, lw=1.6)
    a.axvline(5, ls=":", color="gray")
    a.set(xlabel="Cost per order (basis points)", ylabel="Cumulative return (%)", xticks=costs)
    b.set(ylabel="Value of $10,000 at 5 bp per order")
    b.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    b.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %y"))
    for ax, title in [(a, "Sensitivity to trading costs"), (b, "Portfolio growth after costs")]:
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle(
        f"Decision tree study   /   {daily.Entry.iloc[0]:%d %b %Y} to {daily.End.iloc[-1]:%d %b %Y}",
        fontsize=17,
        weight="bold",
    )
    fig.savefig(out / "comparison.png", dpi=160)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    run()
