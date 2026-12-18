"""A small, explicit publication list. Never copy account or market time series."""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = {
    "Costs": "phase5_results/metrics.csv",
    "Trading rules": "phase6_results/scores.csv",
    "Seven assets": "phase7_results/comparison.csv",
    "Portfolios": "phase9_results/metrics.csv",
    "Boosting": "boosting/metrics.csv",
    "Regimes": "regimes/metrics.csv",
    "Pairs": "pairs/metrics.csv",
}


def publish_local():
    for source in [*FILES.values(), "pairs/screen.csv", "regimes/hmm_transitions.csv"]:
        target = ROOT / "reports" / source
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / "data" / source, target)
    from performance import export

    export()


def explore(st):
    import pandas as pd
    import plotly.graph_objects as go

    from performance import forecast, portfolio

    st.caption("QUANT LAB   /   BACKTESTS     •     11 DEC 2023 – 11 DEC 2026")
    topic = st.selectbox("Experiment", list(FILES), index=3)
    df = pd.read_csv(ROOT / "reports" / FILES[topic], index_col=0)
    st.title(
        {
            "Portfolios": "Portfolio performance",
            "Boosting": "Can models beat the baseline?",
            "Costs": "The cost of trading",
            "Trading rules": "Does trading less help?",
            "Seven assets": "Does the rule work on other assets?",
            "Regimes": "Timing market exposure",
            "Pairs": "Which pairs qualified?",
        }[topic]
    )
    if topic == "Portfolios":
        portfolio(st, df)
    if topic == "Boosting":
        forecast(st, df)
    choice = {
        "Trading rules": ("Net", "Gross", "Worst drawdown", "Orders"),
        "Costs": ("CostDrag", "Gross", "Net", "Orders", "Sharpe"),
        "Seven assets": ("Gap", "Five sessions", "Original tree", "Buy and hold"),
        "Portfolios": ("Drawdown", "Net", "Volatility", "Sharpe", "CVaR95"),
        "Boosting": ("Brier", "AUC", "Accuracy", "Net", "Drawdown"),
        "Regimes": ("Sharpe", "Net", "Mean exposure", "Drawdown"),
        "Pairs": ("Net", "Drawdown", "Volatility", "Final USD"),
    }[topic]
    note = {
        "Trading rules": "A five-session minimum cut the tree from 165 to 109 orders. Its lead over buy-and-hold came from the middle test block.",
        "Costs": "CostDrag is the compounded return lost to fees. The decision tree placed 165 orders at 0.05% each.",
        "Seven assets": "Gap subtracts buy-and-hold from the five-session strategy on each adjusted series. Only Microsoft had a positive gap.",
        "Portfolios": "The minimum-variance allocation experienced the smallest drawdown. Higher returns for maximum Sharpe came with concentrated positions.",
        "Boosting": "Lower Brier scores mean smaller probability errors. The historical up-day rate beat every boosted model. The numbers 7 and 15 count features.",
        "Regimes": "Matched rows hold each model’s average historical exposure constant. They use hindsight and serve only as diagnostics.",
        "Pairs": "The screened account stayed in cash. Example trades ignore qualification. SPY carries different market exposure.",
    }[topic]
    st.caption(note)
    metric = st.radio("Chart measure", choice, horizontal=True)
    raw = {
        "Brier",
        "AUC",
        "Sharpe",
        "Final USD",
        "Orders",
        "Sortino",
        "TN",
        "TP",
        "FN",
        "FP",
        "Gap_bp",
        "Low_bp",
        "High_bp",
        "p",
        "Turnover",
    }
    values = (
        df[metric].dropna().sort_values(ascending=metric not in ("Brier", "CostDrag", "CVaR95"))
    )
    if topic == "Boosting":
        st.caption("The selected model is blue. The historical baseline is gold.")
    fmt = ".4f" if metric in raw else ".2%"
    if metric == "Orders":
        fmt = ".0f"
    if metric == "Final USD":
        fmt = "$,.2f"
    fig = go.Figure(
        go.Bar(
            y=values.index,
            x=values,
            orientation="h",
            marker_color=[
                "#3858ae"
                if topic == "Boosting" and k == st.session_state.get("forecast_pick")
                else "#b17a17"
                if k == "Prior up rate"
                else "#b65b31"
                if x < 0
                else "#08776c"
                for k, x in values.items()
            ],
            texttemplate="%{x:" + fmt + "}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}  %{x:" + fmt + "}<extra></extra>",
        )
    )
    lo, hi = min(values.min(), 0), max(values.max(), 0)
    pad = (hi - lo) * 0.23 or 1
    fig.update_xaxes(
        range=[lo - pad * (lo < 0), hi + pad], showticklabels=False, zerolinecolor="#9eb1b9"
    )
    fig.update_yaxes(automargin=True)
    fig.update_layout(
        height=max(230, 34 * len(values) + 40),
        template="plotly_white",
        margin=dict(t=5, b=5, r=15, l=5),
    )
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})
    st.caption(
        "Net and gross returns cover the full test period. Volatility is annualized. Drawdown measures the decline from a previous peak."
    )
    formats = {k: "{:.4f}" if k in raw or k == "Log loss" else "{:.2%}" for k in df}
    formats.update({k: "{:,.0f}" for k in df if k in ("Orders", "TN", "TP", "FN", "FP")})
    if "Final USD" in df:
        formats["Final USD"] = "${:,.2f}"
    st.dataframe(
        df.style.format(formats, na_rep="—"),
        width="stretch",
    )
    st.download_button("Download results", df.to_csv(), topic + ".csv", "text/csv")
    if topic == "Pairs":
        t = pd.read_csv(ROOT / "reports/pairs/screen.csv")
        block = st.slider("Screening block", 1, 3, 1)
        st.dataframe(t[t.Block == block], hide_index=True)
    if topic == "Regimes":
        t = pd.read_csv(ROOT / "reports/regimes/hmm_transitions.csv")
        block = st.slider("HMM training block", 1, 3, 1)
        st.dataframe(
            t[t.Block == block].set_index("From").drop(columns="Block").style.format("{:.2%}")
        )
    st.caption("Historical simulation · No live orders · Results reuse the same evaluation dates.")


if __name__ == "__main__":
    publish_local()
