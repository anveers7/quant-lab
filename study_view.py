"""Interactive model evaluation using frozen aggregate results."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPORT = Path(__file__).parent / "reports/model_study.json"
FEATURES = {
    "ret1": "1-session return",
    "ret5": "5-session return",
    "ret20": "20-session return",
    "vol20": "20-session volatility",
    "trend50": "Gap to 50-day mean",
}
REF = "Phase 23 ensemble"


def show():
    report = json.loads(REPORT.read_text())
    assets = report["assets"]
    portfolios = pd.DataFrame(report["portfolios"]).T
    st.title("Model study")
    st.caption(
        f"Historical replay · {report['start']} to {report['end']} · 8 test blocks of 63 sessions · No changes to daily forecasts"
    )
    mode = st.radio(
        "Study view", ["Forecast quality", "Feature importance", "Trading costs"], horizontal=True
    )
    if mode == "Trading costs":
        st.subheader("Where did the return go?")
        name = st.selectbox("Signal source", portfolios.index.tolist(), index=1)
        p = portfolios.loc[name]
        for c, k in zip(st.columns(3), ["Gross USD", "Fees USD", "Net USD"]):
            c.metric(k, f"${p[k]:,.2f}", border=True)
        st.write(
            f"**{p.Trades} round trips** · Trading halted after {p.Halt}"
            if p.Halt
            else f"{p.Trades} round trips · No halt"
        )
        st.caption(
            "Gross P&L adds fees back to the trades actually simulated. Removing fees from the strategy entirely could also change position sizes and the halt date."
        )
        if p.Trades:
            st.write(
                f"Average move on selected trades was **{p['Avg overnight']:+.3%} overnight** and **{p['Avg intraday']:+.3%} from open to close**."
            )
        st.caption(
            "The target includes the overnight move, which the simulation misses. Each trade counts equally in these averages. Overnight estimates use adjusted returns and can reflect dividends."
        )
        st.dataframe(
            portfolios.style.format(
                {
                    **{k: "${:,.2f}" for k in ("Gross USD", "Fees USD", "Net USD")},
                    "Avg overnight": "{:+.3%}",
                    "Avg intraday": "{:+.3%}",
                },
                na_rep="—",
            ),
            width="stretch",
        )
        st.caption(
            "Each variant starts with $10,000 and uses equal sizing, a 55% entry threshold, 0.05% per side, no intraday stop and a 10% closing drawdown halt. The halt can end trading on different dates."
        )
        table = portfolios
    else:
        ticker = st.selectbox("Security", list(assets), index=list(assets).index("All securities"))
        asset = assets[ticker]
        if mode == "Feature importance":
            st.subheader("Which inputs mattered to the tuned model?")
            series = pd.Series(asset["importance"]).rename(index=FEATURES).sort_values()
            fig = go.Figure(
                go.Bar(
                    x=series.to_list(),
                    y=series.index,
                    orientation="h",
                    marker_color=["#097a6b" if v > 0 else "#b05a38" for v in series],
                    hovertemplate="%{y} · %{x:+.6f}<extra></extra>",
                )
            )
            fig.update_layout(
                height=360,
                margin=dict(l=2, r=15, t=5, b=5),
                xaxis_title="Change in Brier error after shuffling",
                yaxis=dict(automargin=True),
            )
            st.plotly_chart(fig, config={"displaylogo": False})
            st.caption(
                "Each feature was shuffled ten times within each held-out block. Positive values mean shuffling increased error. Negative values mean it reduced error. Correlated features can share information. This diagnostic does not establish causality."
            )
            table = series.sort_values(ascending=False).to_frame("Brier change")
            st.dataframe(table.style.format("{:+.6f}"), width="stretch")
        else:
            regime = st.selectbox("Market regime", list(asset["scores"]))
            scores = pd.DataFrame(asset["scores"][regime]).T
            base = scores.loc["Prior up rate", "Brier"]
            count = int(scores.Count.iloc[0])
            st.subheader("Does the model beat the historical up rate?")
            st.write(
                f"**{int((scores.Brier < base).sum())} of 6 models** had lower probability error than the baseline across {count:,} ticker observations."
            )
            st.caption(
                "Lower Brier error is better. Accuracy uses a 50% cutoff. Multiple securities on the same day are related observations."
            )
            scores["Brier vs baseline"] = scores.Brier - base
            table = scores.drop(columns="Count")
            st.dataframe(
                table.style.format(
                    {
                        "Accuracy": "{:.2%}",
                        "Brier": "{:.5f}",
                        "Brier vs baseline": "{:+.5f}",
                        "Mean estimate": "{:.2%}",
                        "Observed up": "{:.2%}",
                    }
                ),
                width="stretch",
            )
            st.caption(
                "Core logistic uses five price features. Technicals adds RSI, MACD and Bollinger %B. Regimes adds two SPY indicators. Tuned selects regularization strength. Calibrated remaps the tuned probabilities."
            )
            if regime == "All sessions":
                blocks = pd.DataFrame(asset["blocks"]).set_index("Through")
                fig = go.Figure()
                for m, col in zip(
                    ["Prior up rate", "Tuned", "Calibrated"], ["#69788f", "#4669bc", "#00786e"]
                ):
                    fig.add_scatter(
                        x=blocks.index,
                        y=blocks[m].tolist(),
                        name=m,
                        mode="lines+markers",
                        line_color=col,
                    )
                fig.update_layout(
                    height=310,
                    hovermode="x unified",
                    legend=dict(orientation="h", y=1.22),
                    margin=dict(l=0, r=10, t=42, b=5),
                    xaxis_title="Test block ending",
                    yaxis_title="Brier error",
                )
                st.plotly_chart(fig, config={"displaylogo": False})
                if "Alpha" in blocks:
                    st.caption(
                        "Regularization strength by block · "
                        + " → ".join(str(int(x)) for x in blocks.Alpha)
                    )
    st.download_button("Download selected results", table.to_csv(), "model_study.csv", "text/csv")
    with st.expander("Validation and limitations"):
        st.write(
            "Before each test block, two earlier blocks select the logistic penalty by Brier error. The following two blocks fit a sigmoid calibration using forecasts made on unseen rows. The final logistic model refits on all available labels. Test outcomes never select the penalty or calibration."
        )
        st.write(
            "SPY trend compares the close with its 50-session average. High volatility means 20-session volatility exceeds its trailing 126-session median. Both use data through the signal close."
        )
        st.write(
            "This period was reused during development. Small differences may reflect noise. The study evaluates historical scenarios and does not update the forward trading rules."
        )
