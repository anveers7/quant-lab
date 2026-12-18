"""Long-only portfolio optimization and efficient frontier."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1] / "data"
ASSETS = "SPY QQQ AAPL MSFT NVDA GLD TLT".split()
NAMES = ["Equal weight", "Minimum variance", "Maximum Sharpe", "SPY only"]
COLORS = ["#2466ac", "#00785d", "#bd5319", "#657085"]
LOOKBACK, STEP, COST = 756, 63, 0.0005
EQUAL = np.ones(7) / 7


def prices(folder=ROOT):
    series = {}
    for ticker in ASSETS:
        path = folder / "phase7_prices" / f"{ticker}.csv"
        series[ticker] = pd.read_csv(path, index_col="Date", parse_dates=["Date"])["Adj Close"]
    p = pd.DataFrame(series).sort_index().loc["2016-12-12":"2026-12-11"]
    if (
        len(p) != 2514
        or not p.index.is_unique
        or not np.isfinite(p).all().all()
        or (p <= 0).any().any()
    ):
        raise ValueError("Expected 2,514 aligned positive closes per asset. Check Phase 7 files.")
    return p


def solve(mu, cov, kind, target=None, cap=1.0):
    def objective(w):
        variance = w @ cov @ w
        return -w @ mu / np.sqrt(variance) if kind == "sharpe" else variance

    constraints = [dict(type="eq", fun=lambda w: w.sum() - 1)]
    if target is not None:
        constraints.append(dict(type="eq", fun=lambda w: w @ mu - target))
    result = minimize(
        objective,
        EQUAL,
        method="SLSQP",
        bounds=[(0, cap)] * 7,
        constraints=constraints,
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x.clip(0, 1)
    return w / w.sum()


def estimates(p, entry):
    # At entry close, the latest usable signal is the previous close.
    hist = p.iloc[entry - LOOKBACK - 1 : entry].pct_change().dropna()
    assert len(hist) == LOOKBACK and hist.index[-1] < p.index[entry]
    return hist.mean().to_numpy() * 252, hist.cov().to_numpy() * 252


def rebalance(old, target):
    # Pay on both purchases and sales. Solve for wealth left to invest.
    fee = 0.0
    for _ in range(8):
        fee = COST * np.abs((1 - fee) * target - old).sum()
    return fee


def simulate(p, step=STEP, cap=1.0):
    start = p.index.get_loc("2023-12-11")
    ret = p.pct_change().to_numpy()
    daily, records = [], []
    old = np.zeros((4, 7))
    for i in range(start, len(p) - 1):
        fees = np.zeros(4)
        if (i - start) % step == 0:
            mu, cov = estimates(p, i)
            goals = [
                EQUAL,
                solve(mu, cov, "variance"),
                solve(mu, cov, "sharpe", cap=cap),
                np.eye(7)[0],
            ]
            for j, goal in enumerate(goals):
                fees[j] = rebalance(old[j], goal)
                records.append([p.index[i - 1], p.index[i], NAMES[j], fees[j], *goal])
            old = np.array(goals)
        holdings = old * (1 + ret[i + 1])
        gross = holdings.sum(axis=1)
        daily.append((1 - fees) * gross - 1)
        old = holdings / gross[:, None]  # allow weight drift between rebalances
    r = pd.DataFrame(daily, index=p.index[start + 1 :], columns=NAMES)
    weights = pd.DataFrame(
        records, columns=["Signal", "Entry", "Strategy", "Fee fraction", *ASSETS]
    )
    return r, weights


def summarize(r):
    wealth = (1 + r).cumprod()
    draw = wealth / wealth.cummax().clip(lower=1) - 1
    return pd.DataFrame(
        {
            "Net": wealth.iloc[-1] - 1,
            "CAGR": wealth.iloc[-1] ** (252 / len(r)) - 1,
            "Volatility": r.std() * np.sqrt(252),
            "Sharpe": r.mean() / r.std() * np.sqrt(252),
            "Drawdown": draw.min(),
            "Final USD": wealth.iloc[-1] * 10000,
        }
    )


def frontier(mu, cov):
    minimum = solve(mu, cov, "variance")
    targets = np.linspace(minimum @ mu, mu.max(), 61)
    w = np.array([solve(mu, cov, "variance", t) for t in targets])
    return pd.DataFrame(
        {"Risk": np.sqrt(((w @ cov) * w).sum(axis=1)), "Mean": w @ mu, **dict(zip(ASSETS, w.T))}
    )


def run():
    p = prices()
    r, weights = simulate(p)
    scores = summarize(r)
    mu, cov = estimates(p, p.index.get_loc("2023-12-11"))
    curve = frontier(mu, cov)
    out = ROOT / "phase8_results"
    out.mkdir(exist_ok=True)
    scores.to_csv(out / "metrics.csv", index_label="Strategy")
    weights.to_csv(out / "weights.csv", index=False)
    curve.to_csv(out / "frontier.csv", index=False)
    r.to_csv(out / "net_returns.csv", index_label="End")
    capped, allocations = simulate(p, cap=0.30)
    cap_table = summarize(capped)[2:3].rename(index={"Maximum Sharpe": "Sharpe capped at 30%"})
    cap_table.to_csv(out / "cap_test.csv", index_label="Strategy")
    allocations.query("Strategy == 'Maximum Sharpe'").to_csv(out / "cap_weights.csv", index=False)
    print(cap_table.round(4).to_string())
    sensitivity = []
    for step in [21, 63, 126]:
        trial = r if step == STEP else simulate(p, step)[0]
        sensitivity.append(summarize(trial).assign(Sessions=step))
    pd.concat(sensitivity).to_csv(out / "frequency.csv", index_label="Strategy")
    print(scores.round(4).to_string())
    print("Results saved in", out)
    # Monte Carlo samples are random allocations, not simulated future paths.
    random = np.random.default_rng(42).dirichlet(np.ones(7), 20000)
    risk = np.sqrt(((random @ cov) * random).sum(axis=1))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.7))
    fig.subplots_adjust(top=0.77, bottom=0.23, wspace=0.26, left=0.075, right=0.97)
    a.scatter(risk * 100, random @ mu * 100, s=3, color="#a2bdd6", alpha=0.18, rasterized=True)
    a.plot(curve.Risk * 100, curve.Mean * 100, color="#183554", lw=2)
    wealth = (1 + r).cumprod() * 10000
    for i, name in enumerate(NAMES):
        w = weights.iloc[i][ASSETS].to_numpy(dtype=float)
        a.scatter(
            np.sqrt(w @ cov @ w) * 100,
            w @ mu * 100,
            color=COLORS[i],
            s=70,
            edgecolors="white",
            zorder=4,
        )
        b.plot(r.index, wealth[name], color=COLORS[i], label=name, lw=1.7)
    a.set(xlabel="Annualized volatility (%)", ylabel="Annualized mean return (%)")
    b.yaxis.set_major_formatter("${x:,.0f}")
    b.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    b.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %y"))
    for ax, title in [
        (a, "Initial estimates   /   20,000 random allocations"),
        (b, "Actual backtest   /   growth of $10,000 after costs"),
    ]:
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Portfolio allocation across seven assets", fontsize=18, weight="bold")
    fig.text(
        0.5,
        0.87,
        "11 Dec 2023 – 11 Dec 2026   |   63 sessions between rebalances   |   0.05% per dollar traded",
        ha="center",
    )
    fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.savefig(out / "portfolio.png", dpi=160)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    run()
