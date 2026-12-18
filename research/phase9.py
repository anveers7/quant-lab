"""Risk parity, stress testing and block simulation."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import phase8 as base
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1] / "data"
TARGET = 0.12
NAMES = base.NAMES + ["Capped Sharpe", "Risk parity", "Vol target", "Half Kelly"]
# Illustrative simultaneous shocks. Order matches phase8.ASSETS.
SHOCKS = pd.DataFrame(
    [
        [-0.25, -0.30, -0.32, -0.30, -0.45, 0.05, 0.08],
        [-0.15, -0.20, -0.20, -0.20, -0.28, -0.12, -0.25],
        [0, 0, 0, 0, -0.40, -0.20, 0],
    ],
    index=["Equity selloff", "Stocks and bonds fall", "NVDA and GLD fall"],
    columns=base.ASSETS,
)


def risk_parity(cov):
    # The first-order condition is x_i * (cov @ x)_i = 1 for every asset.
    fit = minimize(
        lambda x: 0.5 * x @ cov @ x - np.log(x).sum(),
        np.ones(len(cov)),
        jac=lambda x: cov @ x - 1 / x,
        method="L-BFGS-B",
        bounds=[(1e-7, None)] * len(cov),
        options={"ftol": 1e-14, "gtol": 1e-10},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x / fit.x.sum()


def targets(p, i):
    mu, cov = base.estimates(p, i)
    full = base.solve(mu, cov, "sharpe")
    capped = base.solve(mu, cov, "sharpe", cap=0.30)
    hist = p.iloc[i - base.LOOKBACK - 1 : i].pct_change().dropna().values @ capped
    # Apply both overlays separately to the same capped allocation.
    scale = min(1.0, TARGET / (hist[-63:].std(ddof=1) * np.sqrt(252)))

    def loss(f):
        return -np.log1p(f * hist).mean()

    opt = minimize_scalar(loss, bounds=(0, 1), method="bounded")
    if not opt.success:
        raise RuntimeError(opt.message)
    fraction = 0.5 * min([0.0, opt.x, 1.0], key=loss)
    return np.array(
        [
            base.EQUAL,
            base.solve(mu, cov, "variance"),
            full,
            np.eye(7)[0],
            capped,
            risk_parity(cov),
            scale * capped,
            fraction * capped,
        ]
    )


def backtest(p):
    first = p.index.get_loc("2023-12-11")
    returns = p.pct_change().values
    w = np.zeros((len(NAMES), 7))
    records, daily = [], []
    for i in range(first, len(p) - 1):
        fees = np.zeros(len(NAMES))
        if (i - first) % base.STEP == 0:
            new = targets(p, i)
            for j, name in enumerate(NAMES):
                fees[j] = base.rebalance(w[j], new[j])
                records.append(
                    [name, p.index[i - 1], p.index[i], fees[j], 1 - new[j].sum(), *new[j]]
                )
            w = new
        cash = 1 - w.sum(axis=1)
        holdings = w * (1 + returns[i + 1])
        gross = holdings.sum(axis=1) + cash
        daily.append((1 - fees) * gross - 1)
        w = holdings / gross[:, None]
    r = pd.DataFrame(daily, index=p.index[first + 1 :], columns=NAMES)
    weights = pd.DataFrame(
        records, columns=["Strategy", "Signal", "Entry", "Fee", "Cash", *base.ASSETS]
    )
    final = pd.DataFrame(w, index=NAMES, columns=base.ASSETS)
    return r, weights, final


def tail(r, level):
    losses = -r
    var = losses.quantile(level)
    return var, losses.where(losses.ge(var, axis=1)).mean()


def bootstrap(r, paths=10000, seed=42):
    # Paired circular blocks preserve the same sampled dates across strategies.
    rng = np.random.default_rng(seed)
    log = np.log1p(r.values)
    terminal, worst = [], []
    for k in range(0, paths, 250):
        start = rng.integers(len(r), size=(min(250, paths - k), 12, 1))
        ids = ((start + np.arange(21)) % len(r)).reshape(len(start), 252)
        growth = np.exp(log[ids].cumsum(axis=1))
        peak = np.maximum(1, np.maximum.accumulate(growth, axis=1))
        terminal.append(growth[:, -1, :] - 1)
        worst.append((growth / peak - 1).min(axis=1))
    end, dd = np.vstack(terminal), np.vstack(worst)
    return pd.DataFrame(
        {
            "P05": np.quantile(end, 0.05, axis=0),
            "Median": np.median(end, axis=0),
            "P95": np.quantile(end, 0.95, axis=0),
            "Loss frequency": (end < 0).mean(axis=0),
            "Drawdown >=20%": (dd <= -0.2).mean(axis=0),
        },
        index=NAMES,
    )


def plot(r, s, stress, mc, out):
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.08, top=0.87, wspace=0.46, hspace=0.38)
    a, b, c, d = ax.flat
    colors = [
        "#617a90",
        "#007665",
        "#ba4c17",
        "#727278",
        "#7156a4",
        "#397395",
        "#007aab",
        "#a76406",
    ]
    for j, name in enumerate(NAMES):
        a.scatter(100 * s.Volatility[name], 100 * s.CAGR[name], color=colors[j], s=38)
        a.annotate(
            str(j + 1),
            (100 * s.Volatility[name], 100 * s.CAGR[name]),
            xytext=(5, 3),
            textcoords="offset points",
        )
    a.margins(0.12)
    a.set(xlabel="Annualized volatility (%)", ylabel="Annualized return (%)")
    labels = [f"{i + 1}  {n}" for i, n in enumerate(NAMES)]
    b.barh(labels, 100 * s.CVaR95, color=colors)
    b.invert_yaxis()
    c.imshow(stress.values, cmap="RdBu", vmin=-0.4, vmax=0.4, aspect="auto")
    c.set_xticks(range(3), ["Equity selloff", "Stocks + bonds", "NVDA + GLD"])
    c.set_yticks(range(8), labels)
    for (i, j), v in np.ndenumerate(stress.values):
        c.text(
            j,
            i,
            f"{v:.1%}",
            ha="center",
            va="center",
            color="white" if abs(v) > 0.24 else "#152838",
        )
    for j, n in enumerate(NAMES):
        d.hlines(j, 100 * mc.P05[n], 100 * mc.P95[n], color=colors[j], linewidth=3)
        d.scatter(100 * mc.Median[n], j, color=colors[j])
    d.set_yticks(range(8), labels)
    d.invert_yaxis()
    d.axvline(0, color="gray", ls="--", lw=1)
    for panel, title in zip(
        ax.flat,
        [
            "Historical return and risk",
            "Average daily loss in the worst 5% (%)",
            "Hypothetical shocks to ending holdings",
            "Resampled one-year returns (%)  |  5th, median, 95th",
        ],
    ):
        panel.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        panel.spines[["right", "top"]].set_visible(False)
        if panel != c:
            panel.set_axisbelow(True)
            panel.grid(axis="x", alpha=0.2)
    fig.suptitle(
        "Portfolio risk review   /   11 Dec 2023 – 11 Dec 2026", weight="bold", fontsize=17, y=0.96
    )
    fig.savefig(out / "risk.png", dpi=160)
    if plt.get_backend().lower() != "agg":
        plt.show()


def run():
    out = ROOT / "phase9_results"
    out.mkdir(exist_ok=True)
    r, w, final = backtest(base.prices())
    scores = base.summarize(r)
    for level in (95, 99):
        scores[f"VaR{level}"], scores[f"CVaR{level}"] = tail(r, level / 100)
    stress = final @ SHOCKS.T
    mc = bootstrap(r)
    final["Cash"] = 1 - final.sum(axis=1)
    for name, frame in [
        ("metrics", scores),
        ("ending_weights", final),
        ("stress", stress),
        ("simulation", mc),
    ]:
        frame.to_csv(out / f"{name}.csv", index_label="Strategy")
    SHOCKS.to_csv(out / "assumed_shocks.csv", index_label="Scenario")
    w.to_csv(out / "rebalances.csv", index=False)
    r.to_csv(out / "daily.csv", index_label="End")
    print(scores.round(4).to_string())
    print("10,000 historical resamples, not forecasts")
    print(mc.round(4).to_string())
    print(out)
    plot(r, scores, stress, mc, out)


if __name__ == "__main__":
    run()
