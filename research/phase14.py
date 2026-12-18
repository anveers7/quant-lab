"""Phase 14 | Causal market regime detection and allocation."""

from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1] / "data"
STATES = ["Low", "Medium", "High"]
MODELS = ["HMM", "GMM", "K-means"]
TARGET = np.array([1.0, 0.65, 0.30])
COST = 0.0005


def prices():
    p = pd.read_csv(ROOT / "indicators.csv", index_col="Date", parse_dates=[0]).Close
    if (
        len(p) != 2514
        or not p.index.is_unique
        or not p.index.is_monotonic_increasing
        or not (np.isfinite(p) & (p > 0)).all()
    ):
        raise ValueError("Expected the original 2,514 positive daily closes.")
    return p


def features(p):
    vol = p.pct_change().rolling(20).std() * np.sqrt(252)
    return pd.DataFrame(
        {"log_vol": np.log(vol), "trend": p.pct_change(20), "drawdown": p / p.rolling(63).max() - 1}
    )


def filter_hmm(model, x):
    """Forward recursion only. Smoothing a whole test segment would use future prices."""
    var = model.covars_.diagonal(axis1=1, axis2=2)
    ll = -0.5 * (np.log(2 * np.pi * var) + (x[:, None, :] - model.means_) ** 2 / var).sum(axis=2)
    prior = model.startprob_
    filtered = []
    for observation in ll:
        joint = np.log(np.maximum(prior, 1e-300)) + observation
        post = np.exp(joint - logsumexp(joint))
        filtered.append(post)
        prior = post @ model.transmat_
    return np.array(filtered)


def infer(p):
    x = features(p)
    output, profiles, matrices = [], [], []
    blocks = np.array_split(np.arange(int(0.70 * len(p)), len(p) - 2), 3)
    for k, b in enumerate(blocks, 1):
        train = x.iloc[: b[0]].dropna()
        scale = StandardScaler().fit(train)
        a = scale.transform(train)
        z = scale.transform(x.iloc[b])
        d = pd.DataFrame(index=p.index[b])
        d.index.name = "Signal"
        d["Block"] = k
        d["Entry"] = p.index[b + 1]
        d["End"] = p.index[b + 2]
        d["Return"] = p.values[b + 2] / p.values[b + 1] - 1
        d["Volatility"] = np.exp(x.log_vol.iloc[b])
        d["Trend"] = x.trend.iloc[b]
        with threadpool_limits(limits=1):
            models = [
                GaussianHMM(3, covariance_type="diag", n_iter=300, tol=0.001, random_state=42).fit(
                    a
                ),
                GaussianMixture(3, n_init=5, random_state=42).fit(a),
                KMeans(3, n_init=20, random_state=42).fit(a),
            ]
        for label, model in zip(MODELS, models):
            centers = model.cluster_centers_ if label == "K-means" else model.means_
            centers = scale.inverse_transform(centers)
            order = centers[:, 0].argsort()
            for j, idx in enumerate(order):
                v, t, dd = centers[idx]
                profiles.append([k, train.index[-1], label, STATES[j], np.exp(v), t, dd])
            if label == "HMM":
                prob = filter_hmm(model, np.vstack([a, z]))[-len(b) :, order]
                d[["P " + s for s in STATES]] = prob
                state = prob.argmax(axis=1)
                for j, row in enumerate(model.transmat_[np.ix_(order, order)]):
                    matrices.append([k, STATES[j], *row])
            else:
                state = order.argsort()[model.predict(z)]
            d[label] = np.array(STATES)[state]
        output.append(d)
    profiles = pd.DataFrame(
        profiles,
        columns=[
            "Block",
            "Training end",
            "Model",
            "State",
            "Geometric volatility",
            "Trend",
            "Drawdown",
        ],
    )
    transitions = pd.DataFrame(matrices, columns=["Block", "From", *STATES])
    return pd.concat(output), profiles, transitions


def simulate(r, w, cost=COST):
    # Rebalance to the target at entry close, charging the absolute amount traded.
    previous = 0.0
    rows = []
    for change, goal in zip(r, w, strict=True):
        fee = 0.0
        for _ in range(8):
            traded = abs(goal * (1 - fee) - previous)
            fee = cost * traded
        gross = 1 + goal * change
        rows.append([(1 - fee) * gross - 1, traded, fee])
        previous = goal * (1 + change) / gross
    return np.asarray(rows).T


def evaluate(d):
    targets = {"Buy and hold": np.ones(len(d)), "Fixed 65%": np.full(len(d), 0.65)}
    for name in MODELS:
        targets[name] = d[name].map(dict(zip(STATES, TARGET))).values
    # These retrospective controls isolate timing from average market exposure.
    for name in MODELS:
        targets[name + " matched"] = np.full(len(d), targets[name].mean())
    scores = []
    for name, w in targets.items():
        net, traded, fees = simulate(d.Return, w)
        growth = (1 + net).cumprod()
        dd = growth / np.maximum.accumulate(np.maximum(growth, 1)) - 1
        annual = net.std(ddof=1) * np.sqrt(252)
        d[name + " target"] = w
        d[name + " wealth"] = growth
        d[name + " net"] = net
        d[name + " fee fraction"] = fees
        scores.append(
            [
                name,
                w.mean(),
                growth[-1] - 1,
                annual,
                252 * net.mean() / annual,
                dd.min(),
                traded.sum(),
                *[np.prod(1 + net[d.Block == b]) - 1 for b in (1, 2, 3)],
            ]
        )
    return pd.DataFrame(
        scores,
        columns=[
            "Strategy",
            "Mean exposure",
            "Net",
            "Volatility",
            "Sharpe",
            "Drawdown",
            "Turnover",
            "Block 1",
            "Block 2",
            "Block 3",
        ],
    ).set_index("Strategy")


def plot(d, out):
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.ticker import StrMethodFormatter

    colors = ["#007b69", "#e2ae42", "#be4a38"]
    fig, (a, b, c) = plt.subplots(
        3, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1, 2.8]}
    )
    fig.subplots_adjust(left=0.1, right=0.96, top=0.86, bottom=0.10, hspace=0.39)
    fig.text(
        0.10,
        0.945,
        "Market regimes and portfolio growth",
        fontsize=21,
        weight="bold",
        color="#15334a",
    )
    fig.text(
        0.10,
        0.903,
        "S&P 500 price index    /    11 Dec 2023 – 11 Dec 2026    /    753 holding intervals    /    USD",
        fontsize=11,
    )
    t = np.arange(len(d))
    a.plot(t, d.Volatility * 100, color="#304e73", lw=1.75)
    a.set_title("Trailing 20-session volatility  ·  annualized %", loc="left", weight="bold")
    b.imshow(
        [d[m].map(dict(zip(STATES, range(3)))) for m in MODELS],
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(colors),
        vmin=0,
        vmax=2,
    )
    b.set_yticks(range(3), MODELS)
    b.set_title("Volatility regime", loc="left", weight="bold")
    b.legend(
        handles=[
            patches.Patch(color=color, label=f"{s}  /  {w:.0%} invested")
            for color, s, w in zip(colors, STATES, TARGET)
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    for name, color, style in zip(
        ["Buy and hold", "Fixed 65%", *MODELS],
        ["#132d48", "#707883", "#007b69", "#a55b14", "#654cb6"],
        ["--", ":", "-", "-", "-"],
    ):
        c.plot(t, d[name + " wealth"] * 10000, label=name, color=color, ls=style, lw=1.7)
    c.set_title("Growth of $10,000 after costs", loc="left", weight="bold")
    c.legend(loc="upper left", ncol=3, fontsize=9, frameon=False)
    c.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ticks = np.linspace(0, len(d) - 1, 7).astype(int)
    c.set_xticks(ticks, d.End.iloc[ticks].dt.strftime("%b %Y"))
    for panel in [a, b, c]:
        panel.spines[:].set_visible(False)
        if panel != b:
            panel.grid(axis="y", alpha=0.25)
    fig.text(
        0.1,
        0.025,
        "States use the signal close. Allocations take effect one session later. Each dollar traded costs 0.05%.",
        fontsize=10,
    )
    fig.savefig(out / "regimes.png", dpi=160)
    if plt.get_backend().lower() != "agg":
        plt.show()


def run():
    out = ROOT / "regimes"
    out.mkdir(exist_ok=True)
    d, profiles, transitions = infer(prices())
    table = evaluate(d)
    table.to_csv(out / "metrics.csv")
    d.to_csv(out / "daily.csv")
    profiles.to_csv(out / "profiles.csv", index=False)
    transitions.to_csv(out / "hmm_transitions.csv", index=False)
    observations = []
    for name in MODELS:
        for state in STATES:
            part = d[d[name] == state]
            observations.append(
                [name, state, len(part), part.Return.mean(), part.Return.std() * np.sqrt(252)]
            )
    pd.DataFrame(
        observations,
        columns=[
            "Model",
            "Regime",
            "Sessions",
            "Mean holding return",
            "Annualized holding volatility",
        ],
    ).to_csv(out / "state_summary.csv", index=False)
    print(table.round(4).to_string())
    print("Saved", out)
    plot(d, out)


if __name__ == "__main__":
    run()
