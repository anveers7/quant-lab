"""Phase 13 research only. No broker, paper ledger or scheduler access."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1] / "data"
OUT = ROOT / "boosting"
COST = 0.0005


def inputs():
    data = ROOT
    p = pd.read_csv(data / "indicators.csv", index_col="Date", parse_dates=[0]).Close
    x = pd.read_csv(data / "phase4_features.csv", index_col="Date", parse_dates=[0])
    prior = pd.read_csv(data / "phase4_predictions.csv", index_col="Signal date", parse_dates=[0])
    if (
        not p.index.is_unique
        or not p.index.is_monotonic_increasing
        or not x.index.equals(p.index[49:])
    ):
        raise ValueError("Unexpected price or feature dates")
    r = p.shift(-2) / p.shift(-1) - 1
    test = np.arange(int(0.7 * len(p)), len(p) - 2)
    if not prior.index.equals(p.index[test]):
        raise ValueError("Prediction dates mismatch")
    np.testing.assert_allclose(prior.Return, r.iloc[test], atol=1e-12)
    return x.reindex(p.index), r, test, prior


def predict(x, y, block):
    from xgboost import XGBClassifier

    # Outcomes at t require close t+2. Leave two rows out before every fold.
    train = x.iloc[: block[0] - 2].dropna()
    target = y.loc[train.index]
    assert x.index[x.index.get_loc(train.index[-1]) + 2] < x.index[block[0]]
    selector = SelectKBest(f_classif, k=7).fit(train, target)
    chosen = list(train.columns[selector.get_support()])
    scores = {}
    for label, cols in [("15", list(train.columns)), ("7", chosen)]:
        models = {
            "Gradient boost": GradientBoostingClassifier(
                n_estimators=80,
                max_depth=2,
                learning_rate=0.04,
                min_samples_leaf=40,
                random_state=42,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=80,
                max_depth=2,
                learning_rate=0.04,
                min_child_weight=10,
                reg_lambda=5,
                tree_method="hist",
                random_state=42,
                n_jobs=1,
            ),
        }
        for name, model in models.items():
            model.fit(train[cols], target)
            scores[name + " / " + label] = model.predict_proba(x.iloc[block][cols])[:, 1].astype(
                float
            )
    return pd.DataFrame(scores, index=x.index[block]), chosen, float(target.mean())


def logits(series):
    return logit(np.clip(series.to_numpy(), 1e-6, 1 - 1e-6)).reshape(-1, 1)


def forecast(x, r, test):
    y = (r > 0).astype(int)
    pieces, details = [], []
    for k, block in enumerate(np.array_split(test, 3), 1):
        # Calibrate on three earlier out-of-sample prediction windows.
        history = np.arange(block[0] - 2 - 378, block[0] - 2)
        assert history[-1] + 2 < block[0]
        earlier = pd.concat([predict(x, y, b)[0] for b in np.split(history, 3)])
        raw, cols, rate = predict(x, y, block)
        result = raw.copy()
        for col in raw:
            calibration = LogisticRegression().fit(logits(earlier[col]), y.loc[earlier.index])
            result[col + " calibrated"] = calibration.predict_proba(logits(raw[col]))[:, 1]
        result["Prior up rate"] = rate
        pieces.append(result)
        details.append([k, x.index[history[-1] + 2], raw.index[0], raw.index[-1], *cols])
    audit = pd.DataFrame(
        details,
        columns=["Block", "Last outcome", "First signal", "Last signal"]
        + [f"Feature {i}" for i in range(1, 8)],
    )
    return pd.concat(pieces), audit


def score(prob, r):
    y = (r > 0).astype(int)
    rows = []
    curves = {}
    for name in prob:
        s = prob[name]
        pos = (s > 0.5).astype(int)
        orders = pos.diff().fillna(pos.iloc[0]).abs()
        wealth = ((1 - COST * orders) * (1 + pos * r)).cumprod()
        curves[name] = wealth
        rows.append(
            [
                name,
                roc_auc_score(y, s),
                brier_score_loss(y, s),
                log_loss(y, s),
                (pos == y).mean(),
                pos.mean(),
                int(orders.sum()),
                wealth.iloc[-1] - 1,
                (wealth / wealth.cummax().clip(lower=1) - 1).min(),
            ]
        )
    metrics = pd.DataFrame(
        rows,
        columns=[
            "Model",
            "AUC",
            "Brier",
            "Log loss",
            "Accuracy",
            "Exposure",
            "Orders",
            "Net",
            "Drawdown",
        ],
    ).set_index("Model")
    return metrics, pd.DataFrame(curves)


def chart(m):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 6), sharey=True)
    fig.subplots_adjust(left=0.246, right=0.965, bottom=0.13, top=0.79, wspace=0.23)
    fig.text(
        0.045,
        0.92,
        "Do boosted trees improve the forecasts?",
        fontsize=20,
        weight="bold",
        color="#162e42",
    )
    fig.text(
        0.045,
        0.855,
        "S&P 500 price index    /    753 intervals    /    11 Dec 2023 – 11 Dec 2026    /    0.05% per order",
        fontsize=11,
    )
    colors = [
        "#067669" if "calibrated" in n else "#305fb2" if " / " in n else "#617489" for n in m.index
    ]
    for ax, col, label, base in zip(
        axes,
        ["AUC", "Brier", "Net"],
        ["AUC · higher is better", "Brier · lower is better", "Net return after costs"],
        [0.5, m.loc["Prior up rate", "Brier"], m.loc["Buy and hold", "Net"]],
    ):
        ax.axvline(base, color="#ae5421", ls="--", lw=1)
        for i, v in enumerate(m[col]):
            if pd.isna(v):
                continue
            ax.scatter(v, i, color=colors[i], s=46)
            ax.annotate(
                f"{v:.1%}" if col == "Net" else f"{v:.4f}",
                (v, i),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
        ax.set_yticks(range(len(m)), m.index)
        ax.set_title(label, loc="left", fontsize=11, weight="bold")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + 0.33 * (hi - lo))
        ax.tick_params(axis="x", labelbottom=False, length=0)
    axes[0].invert_yaxis()
    fig.text(
        0.045,
        0.055,
        "Dashed lines mark chance AUC, the historical up-rate Brier score and buy-and-hold return. Green marks calibrated estimates.",
        fontsize=10,
    )
    fig.savefig(OUT / "comparison.png", dpi=160)
    if plt.get_backend().lower() != "agg":
        plt.show()


def run():
    x, r, test, prior = inputs()
    prob, audit = forecast(x, r, test)
    old = ["Logistic regression", "Decision tree", "Random forest"]
    prob = pd.concat(
        [
            prior[["Buy and hold"]],
            prob[["Prior up rate"]],
            prior[old],
            prob.drop(columns="Prior up rate"),
        ],
        axis=1,
    )
    m, wealth = score(prob, r.loc[prior.index])
    for col in ["Buy and hold", *old]:
        np.testing.assert_allclose(wealth[col], prior[col + " wealth"], atol=1e-10)
    m.loc["Buy and hold", ["AUC", "Brier", "Log loss", "Accuracy"]] = np.nan
    OUT.mkdir(exist_ok=True)
    m.to_csv(OUT / "metrics.csv")
    audit.to_csv(OUT / "features.csv", index=False)
    prior[["Entry", "End", "Return", "Block"]].join(prob).to_csv(OUT / "predictions.csv")
    wealth.set_axis(prior.End).to_csv(OUT / "wealth.csv")
    per_block = []
    for b in [1, 2, 3]:
        q = prob.loc[prior.Block == b]
        z = score(q, r.loc[q.index])[0][["AUC", "Brier", "Log loss", "Accuracy"]].drop(
            index="Buy and hold"
        )
        per_block.append(z.assign(Block=b))
    pd.concat(per_block).to_csv(OUT / "blocks.csv")
    print(m.round(5).to_string())
    print("Saved to", OUT)
    chart(m)


if __name__ == "__main__":
    run()
