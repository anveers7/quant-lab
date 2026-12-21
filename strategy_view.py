"""Frozen turnover study. The controls cannot alter the daily simulation."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPORT = Path(__file__).parent / "reports/strategies.csv"


def describe(row):
    agreement = "all three above 50%" if row.Unanimous else "no vote filter"
    cost = "no return filter" if row.MinBP < 0 else f"{row.MinBP} bp minimum net"
    return f"{row.Threshold}% entry · {row.Hold} session{'s' if row.Hold != 1 else ''} · {agreement} · {cost}"


def show():
    data = pd.read_csv(REPORT)
    st.title("Trading frequency")
    st.caption(
        "54 rule combinations · Historical research only · No changes to the paper portfolio"
    )
    selected = data[data.Selected].set_index("Window")
    st.write(f"**Selected using the first 252 sessions**  \n{describe(selected.loc['Selection'])}")
    st.info(
        f"The selected rule returned {selected.loc['Selection', 'Net']:+.2%} during selection and {selected.loc['Evaluation', 'Net']:+.2%} in the following 252 sessions. These market dates were used in earlier studies."
    )
    window = st.radio("Test window", ["Selection", "Evaluation", "Full"], index=1, horizontal=True)
    frame = data[data.Window == window].copy()
    base = frame[frame.ID == 0].iloc[0]
    chosen = selected.loc[window]
    st.caption(
        f"{base.Start} to {base.End} · Each window starts at $10,000. Full runs continuously without a reset."
    )
    custom = st.toggle("Explore another rule")
    if custom:
        cols = st.columns(4)
        threshold = cols[0].selectbox(
            "Entry probability", [55, 58, 60], format_func=lambda v: f"{v}%"
        )
        hold = cols[1].selectbox("Sessions held", [1, 3, 5], index=2)
        agree = cols[2].selectbox("Require agreement", ["Yes", "No"]) == "Yes"
        edge = cols[3].selectbox("Minimum net estimate", ["Off", "0 bp", "10 bp"])
        floor = {"Off": -1, "0 bp": 0, "10 bp": 10}[edge]
        chosen = frame[
            (frame.Threshold == threshold)
            & (frame.Hold == hold)
            & (frame.Unanimous == agree)
            & (frame.MinBP == floor)
        ].iloc[0]
        st.caption("Exploring these results after seeing them cannot establish a new winner.")
    st.subheader("Comparison with daily trading")
    st.caption(
        "Baseline · 55% average entry probability, one session, no vote or return filter. Changes below use the same window."
    )
    cols = st.columns(4)
    cols[0].metric(
        "Net return", f"{chosen.Net:+.2%}", f"{(chosen.Net - base.Net) * 100:+.2f} pp", border=True
    )
    cols[1].metric(
        "Round trips",
        int(chosen.Trades),
        f"{int(chosen.Trades - base.Trades):+d}",
        delta_color="inverse",
        border=True,
    )
    cols[2].metric(
        "Fees",
        f"${chosen.Fees:,.2f}",
        f"{chosen.Fees - base.Fees:+,.2f} USD",
        delta_color="inverse",
        border=True,
    )
    cols[3].metric(
        "Max drawdown",
        f"{chosen.Drawdown:.2%}",
        f"{(chosen.Drawdown - base.Drawdown) * 100:+.2f} pp",
        border=True,
    )
    pair = pd.DataFrame(
        [base.to_dict(), chosen.to_dict()],
        index=["Daily baseline", "Explored rule" if custom else "Selected rule"],
    )
    pair["Net USD"] = (pair.Net * 10000).round(2)
    pair = pair.rename(
        columns={"Halt": "Halt date", "Gross": "Gross USD", "Exposure": "Avg exposure"}
    )
    st.dataframe(
        pair[
            ["Gross USD", "Fees", "Net USD", "Net", "Avg exposure", "Sharpe", "Halt date"]
        ].style.format(
            {
                "Gross USD": "{:,.2f}",
                "Fees": "{:,.2f}",
                "Net USD": "{:,.2f}",
                "Net": "{:.2%}",
                "Avg exposure": "{:.2%}",
                "Sharpe": "{:.2f}",
            },
            na_rep="—",
        ),
        width="stretch",
    )
    st.subheader("Round trips and net return")
    fig = go.Figure()
    for h, color in zip([1, 3, 5], ["#73829d", "#4c65b9", "#00776c"]):
        group = frame[frame.Hold == h]
        fig.add_scatter(
            x=group.Trades.tolist(),
            y=group.Net.tolist(),
            mode="markers",
            name=f"{h} session" + ("s" if h > 1 else ""),
            text=[describe(row) for _, row in group.iterrows()],
            marker=dict(size=10, color=color, opacity=0.8),
            hovertemplate="%{text}<br>%{x} trades · %{y:.2%}<extra></extra>",
        )
    for row, label, symbol in [
        (base, "Baseline", "square-open"),
        (chosen, "Explored" if custom else "Selected", "diamond-open"),
    ]:
        fig.add_scatter(
            x=[row.Trades],
            y=[row.Net],
            mode="markers",
            name=label,
            marker=dict(size=17, symbol=symbol, color="#ae551e", line_width=2),
            hovertemplate="%{x} trades · %{y:.2%}<extra>%{fullData.name}</extra>",
        )
    fig.add_hline(y=0, line_dash="dot")
    fig.update_layout(
        height=365,
        legend=dict(orientation="h", y=1.24),
        xaxis_title="Completed round trips",
        yaxis_tickformat=".1%",
        margin=dict(t=70, b=5, l=5, r=12),
    )
    st.plotly_chart(fig, config={"displaylogo": False})
    st.caption(
        "Holding overnight changes market exposure. Fee savings alone do not explain the difference in returns."
    )
    with st.expander("How to interpret the controls"):
        st.write(
            "Each entry uses the mean of logistic regression, random forest and XGBoost probabilities. Agreement requires each estimate to exceed 50%. The models still forecast one session ahead."
        )
        st.write(
            "The return filter averages fee-adjusted returns for the same ticker and holding period from the prior 252 sessions, using forecasts within 2.5 percentage points of the current estimate. At least 15 completed examples are required. Ten basis points equals 0.10%."
        )
        st.write(
            "Eligible positions enter together at the open and exit at the final close of the holding period. No new entries occur while invested. The 20% security and 80% portfolio caps apply at entry. Each side costs 0.05%. A 10% closing drawdown stops entries and liquidates remaining positions at the next open."
        )
        st.write(
            "Selection maximizes net return among rules with at least 30 completed round trips in the first window. The chosen settings stay fixed through evaluation. Sharpe includes cash days with zero interest. No spread, taxes or slippage are modeled."
        )
    st.download_button(
        "Download all 54 rules and three windows",
        data.to_csv(index=False),
        "trading_frequency.csv",
        "text/csv",
    )
