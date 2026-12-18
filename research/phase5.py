"""Calibration diagnostics, permutation importance and block bootstrap."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import phase4
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1] / "data"


def bootstrap(diff, length=20, reps=10000):
    """Paired circular block resampling. Test equal mean daily net returns."""
    rng = np.random.default_rng(42)
    n = len(diff)
    samples = []
    for _ in range(reps // 500):
        start = rng.integers(n, size=(500, (n + length - 1) // length, 1))
        indices = ((start + np.arange(length)) % n).reshape(500, -1)[:, :n]
        samples.extend(diff[indices].mean(axis=1))
    samples = np.array(samples)
    delta = diff.mean()
    # Center resamples at zero for a two-sided test under the null.
    p = (1 + (abs(samples - delta) >= abs(delta)).sum()) / (len(samples) + 1)
    radius = np.percentile(abs(samples - delta), 95)
    return [delta * 10000, (delta - radius) * 10000, (delta + radius) * 10000, p]


def importance(prices, daily):
    # Recreate each Phase 4 model using only fully realized training outcomes.
    x = phase4.features(prices)
    y = prices.shift(-2) > prices.shift(-1)
    blocks = []
    for number, test in daily.groupby("Block"):
        first = prices.index.get_loc(test.index[0])
        train = x.iloc[: first - 2].dropna()
        results = {}
        for name, model in phase4.models().items():
            model.fit(train, y.loc[train.index].astype(int))
            inputs = x.loc[test.index]
            np.testing.assert_allclose(
                model.predict_proba(inputs)[:, 1],
                test[name],
                atol=1e-7,
                err_msg="Re-run phase4.py with your current data and libraries.",
            )
            result = permutation_importance(
                model, inputs, test.Return > 0, scoring="roc_auc", n_repeats=5, random_state=42
            )
            results[name] = result.importances_mean
        block = pd.DataFrame(results, index=x.columns)
        block.index.name = "Feature"
        block["Block"] = number
        blocks.append(block)
    return pd.concat(blocks), x.loc[daily.index].corr()


def heat(ax, data, title, scale, digits):
    im = ax.imshow(data, cmap="RdBu", vmin=-scale, vmax=scale, aspect="auto")
    ax.set_xticks(
        range(data.shape[1]),
        data.columns,
        rotation=60 if digits == 1 else 0,
        ha="right" if digits == 1 else "center",
        fontsize=8,
    )
    ax.set_yticks(range(len(data)), data.index, fontsize=8)
    for (i, j), val in np.ndenumerate(data.values):
        ax.text(
            j,
            i,
            f"{val:.{digits}f}",
            ha="center",
            va="center",
            fontsize=7 if digits == 1 else 9,
            color="white" if abs(val) > 0.58 * scale else "#132f45",
        )
    ax.set_title(title, loc="left", weight="bold", pad=12)
    return im


def run():
    if not (ROOT / "phase4_predictions.csv").exists():
        phase4.run()
    daily = pd.read_csv(ROOT / "phase4_predictions.csv", index_col=0, parse_dates=[0])
    prices = pd.read_csv(ROOT / "indicators.csv", index_col=0, parse_dates=[0]).Close
    out = ROOT / "phase5_results"
    out.mkdir(exist_ok=True)
    ret = daily.Return.to_numpy()
    expected = prices.shift(-2) / prices.shift(-1) - 1
    np.testing.assert_allclose(expected.loc[daily.index], ret, atol=1e-12)
    up = ret > 0
    imp, corr = importance(prices, daily)
    imp.to_csv(out / "importance_by_block.csv")
    avg = imp.drop(columns="Block").groupby(level=0).mean()
    avg.to_csv(out / "mean_importance.csv")
    corr.to_csv(out / "correlations.csv")
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    roc, bars, matrix, interval = axes.flat
    roc.plot([0, 1], [0, 1], ls="--", color="gray")
    names = ["Buy and hold", *phase4.models()]
    for name, color in zip(names, ["gray", "#2166ac", "#007566", "#b44e15"]):
        prob = daily[name].to_numpy()
        position = (prob > 0.5).astype(int)
        orders = abs(np.diff(position, prepend=0))
        gross = 1 + ret * position
        net = gross * (1 - phase4.COST * orders) - 1
        np.testing.assert_allclose((1 + net).cumprod(), daily[name + " wealth"])
        tn, fp, fn, tp = confusion_matrix(up, position, labels=[0, 1]).ravel()
        auc = roc_auc_score(up, prob)
        if name == names[0]:
            benchmark = net
            stats = [0, 0, 0, np.nan]
        else:
            stats = bootstrap(net - benchmark)
            fpr, tpr, _ = roc_curve(up, prob)
            roc.plot(fpr, tpr, label=f"{name}  {auc:.3f}", color=color)
        # Annualized using 252 sessions, zero risk-free rate and zero target.
        sharpe = np.sqrt(252) * net.mean() / net.std(ddof=1)
        sortino = np.sqrt(252) * net.mean() / np.sqrt(np.mean(np.minimum(net, 0) ** 2))
        before, after = gross.prod() - 1, (1 + net).prod() - 1
        rows.append(
            [
                name,
                orders.sum(),
                before,
                after,
                before - after,
                sharpe,
                sortino,
                auc,
                tn,
                fp,
                fn,
                tp,
                *stats,
            ]
        )
    df = pd.DataFrame(
        rows,
        columns="Model Orders Gross Net CostDrag Sharpe Sortino AUC TN FP FN TP Gap_bp Low_bp High_bp p".split(),
    ).set_index("Model")
    df.to_csv(out / "metrics.csv")
    print(df.round(4).to_string())
    roc.set(
        title="Can the models distinguish up days?",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    roc.legend(loc="lower right")
    (df[["Gross", "Net"]] * 100).plot.barh(ax=bars, color=["#93b8d5", "#00695d"])
    bars.set(title="Compounded return before and after costs", xlabel="Return (%)", ylabel="")
    heat(
        matrix,
        df[["TN", "FP", "FN", "TP"]].rename(
            columns=dict(TN="Correct flat/down", FP="False up", FN="Missed up", TP="Correct up")
        ),
        "Direction predictions by actual outcome",
        len(ret) * 0.6,
        0,
    )
    sub = df.iloc[1:]
    interval.errorbar(
        sub.Gap_bp,
        sub.index,
        xerr=[sub.Gap_bp - sub.Low_bp, sub.High_bp - sub.Gap_bp],
        fmt="o",
        capsize=5,
        color="#2166ac",
    )
    interval.axvline(0, ls="--", color="gray")
    interval.set(
        title="Mean daily net return minus buy and hold",
        xlabel="Basis points per day, 95% block bootstrap interval",
    )
    fig.suptitle(
        f"Model evaluation   /   {daily.Entry.iloc[0]} to {daily.End.iloc[-1]}",
        fontsize=17,
        weight="bold",
    )
    fig.savefig(out / "evaluation.png", dpi=160)
    fig, axes = plt.subplots(
        1, 2, figsize=(16, 8), layout="constrained", gridspec_kw={"width_ratios": [1.4, 1]}
    )
    heat(axes[0], corr, "Feature correlations during testing", 1, 1)
    heat(axes[1], avg, "Mean AUC decrease after shuffling", max(0.001, avg.abs().max().max()), 3)
    fig.suptitle(
        "Feature diagnostics   /   Blue is positive, red is negative", fontsize=16, weight="bold"
    )
    fig.savefig(out / "features.png", dpi=160)
    print("Saved", out)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    run()
