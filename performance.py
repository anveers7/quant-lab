"""Monthly portfolio summaries for the public dashboard."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
PATH = ROOT / "reports/phase9_results/monthly.csv"
STRATEGIES = ["Minimum variance", "Equal weight", "Maximum Sharpe", "SPY only"]


def summarize(daily):
    returns = daily[STRATEGIES]
    if (
        not returns.index.is_monotonic_increasing
        or not returns.index.is_unique
        or returns.isna().any().any()
    ):
        raise ValueError("Expected complete, ordered returns with unique dates")
    growth = (1 + returns).cumprod()
    draw = growth / growth.cummax().clip(lower=1) - 1
    months = growth.index.to_period("M")
    rows = []
    for date in growth.groupby(months).tail(1).index:
        worst = draw.loc[months == date.to_period("M")].min()
        for name in STRATEGIES:
            rows.append((date.date(), name, growth.at[date, name], worst[name]))
    return pd.DataFrame(rows, columns=["Through", "Strategy", "Growth", "Worst drawdown"])


def export():
    daily = pd.read_csv(ROOT / "data/phase9_results/daily.csv", index_col="End", parse_dates=True)
    summarize(daily).to_csv(PATH, index=False, float_format="%.10f")


def portfolio(st, scores):
    data = pd.read_csv(PATH, parse_dates=["Through"])
    left, right = st.columns([2, 1])
    name = left.selectbox("Allocation", STRATEGIES[:-1])
    start = right.number_input("Starting USD", 100, 10000000, 10000, 100)
    row = scores.loc[name]
    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ["Ending USD", "Net return", "Max drawdown", "Sharpe"],
        [
            f"${start * (1 + row.Net):,.0f}",
            f"{row.Net:.2%}",
            f"{row.Drawdown:.2%}",
            f"{row.Sharpe:.2f}",
        ],
    ):
        col.metric(label, value, border=True)
    view = st.radio("Portfolio chart", ["Equity", "Drawdown"], horizontal=True)
    equity = view == "Equity"
    fig = go.Figure()
    for key, color in [(name, "#00786e"), ("SPY only", "#526cba")]:
        series = data[data.Strategy == key].set_index("Through")
        values = series.Growth * start if equity else series["Worst drawdown"]
        values = pd.concat(
            [pd.Series([start if equity else 0], index=[pd.Timestamp("2023-12-11")]), values]
        )
        fig.add_scatter(
            x=values.index,
            y=values,
            name=key,
            mode="lines",
            line=dict(width=2.7, color=color, dash="solid" if key == name else "dot"),
            hovertemplate=("%{y:$,.2f}" if equity else "%{y:.2%}")
            + "<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(
        height=340,
        hovermode="x unified",
        margin=dict(l=0, r=10, t=40, b=5),
        legend=dict(orientation="h", y=1.16),
        template="plotly_white",
    )
    fig.update_yaxes(tickformat="$,.0f" if equity else ".0%", gridcolor="#e5ecef")
    st.plotly_chart(fig, theme=None, config={"displaylogo": False})
    st.caption(
        "Each point after the start shows the last available balance of the month."
        if equity
        else "Each month shows its deepest daily decline from the running peak, including earlier months."
    )
    st.caption(
        "First and last months are partial. SPY uses adjusted prices. Starting capital scales the simulation."
    )
    st.subheader("Compare all four allocations")


def forecast(st, scores):
    models = scores.dropna(subset=["Brier"]).drop(index="Prior up rate")
    name = st.selectbox(
        "Forecast model",
        list(models.index),
        key="forecast_pick",
        index=list(models.index).index("XGBoost / 15"),
    )
    ref = scores.loc["Prior up rate"]
    model = models.loc[name]
    for col, metric, fmt in zip(st.columns(3), ["Brier", "Accuracy", "Net"], [".4f", ".2%", ".2%"]):
        col.metric(
            metric,
            format(model[metric], fmt),
            f"{model[metric] - ref[metric]:+.4f}"
            if metric == "Brier"
            else f"{100 * (model[metric] - ref[metric]):+.2f} pp",
            delta_color="inverse" if metric == "Brier" else "normal",
            border=True,
        )
    st.caption(
        "Changes compare the selected model with the historical up-day rate. Lower Brier error is better. Accuracy and return differences use percentage points."
    )
