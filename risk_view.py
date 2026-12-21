"""Interactive comparison of frozen, historical simulations."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPORT = Path(__file__).resolve().parent / "reports/risk_study.json"


def show():
    study = json.loads(REPORT.read_text())
    df = pd.DataFrame(study["Results"])
    base = df.iloc[0]
    st.title("Risk lab")
    st.caption(
        f"Historical simulation · {study['Start']} to {study['End']} · {study['Sessions']} sessions · $10,000 initial equity"
    )
    losses = (df.Net < 0).sum()
    halted = df.Halted.notna().sum()
    st.info(
        f"{losses} of {len(df)} variants lost money. {halted} reached the 10% closing drawdown halt. Each halted variant stayed in cash for the rest of the test."
    )
    a, b = st.columns(2)
    rule = a.selectbox("Position sizing", df.Rule.unique().tolist(), index=3)
    stop = b.radio("Intraday stop", ["Off", "1%", "2%", "3%"], horizontal=True, index=2)
    pct = 0 if stop == "Off" else int(stop[0])
    row = df[(df.Rule == rule) & (df.Stop == pct)].iloc[0]
    st.caption(
        "Changes below are relative to equal sizing with no intraday stop. A positive drawdown difference means a smaller loss from peak equity."
    )
    for col, (field, label, fmt) in zip(
        st.columns(4),
        [
            ("End", "Ending USD", "$"),
            ("Net", "Net return", "%"),
            ("Drawdown", "Max drawdown", "%"),
            ("Sharpe", "Sharpe", "x"),
        ],
    ):
        value = row[field]
        diff = value - base[field]
        if fmt == "$":
            rendered = f"${value:,.2f}"
            delta = f"{diff:+,.2f} USD"
        elif fmt == "%":
            rendered = f"{value:.2%}"
            delta = f"{diff * 100:+.2f} pp"
        else:
            rendered = f"{value:.2f}" if pd.notna(value) else "—"
            delta = f"{diff:+.2f}" if pd.notna(diff) else None
        col.metric(label, rendered, delta if row.name != base.name else None, border=True)
    measure = st.radio("Chart", ["Equity", "Drawdown"], horizontal=True)
    equity = measure == "Equity"
    fig = go.Figure()
    for item, label, color, dash in [
        (row, f"{rule} · {stop}", "#00796c", "solid"),
        (base, "Equal sizing · Off", "#6376b4", "dot"),
    ]:
        if dash == "dot" and row.name == base.name:
            continue
        fig.add_scatter(
            x=study["Months"],
            y=item.Equity if equity else item.Worst,
            name=label,
            mode="lines+markers",
            line=dict(width=2.4, color=color, dash=dash),
            marker_size=5,
            hovertemplate=("%{y:$,.2f}" if equity else "%{y:.2%}")
            + "<extra>%{fullData.name}</extra>",
        )
    fig.add_hline(y=10000 if equity else -0.1, line_dash="dash", line_color="#bd7837")
    fig.update_layout(
        height=330,
        hovermode="x unified",
        margin=dict(l=0, t=45, b=5, r=10),
        xaxis=dict(type="category", nticks=9),
        yaxis_tickformat="$,.0f" if equity else ".1%",
        legend=dict(orientation="h", y=1.2),
    )
    st.plotly_chart(fig, config={"displaylogo": False})
    st.caption(
        "Last available equity each month. The dashed line marks starting capital."
        if equity
        else "Deepest daily drawdown in each month. The dashed line marks the closing halt threshold."
    )
    st.write(
        f"**{row.Trades} round trips** · {row.Stops} stop exits · ${row.Fees:,.2f} in fees · {row.Exposure:.1%} average opening exposure"
    )
    if row.Halted:
        st.write(
            f"Trading halted after the **{row.Halted}** close. The portfolio held cash through {study['End']}."
        )
    with st.expander("How sizing, stops and costs work"):
        st.write(
            "The three direction models refit every 63 sessions. Before each open, an average probability of at least 55% qualifies. Eligible tickers share up to 80% of equity equally, with a 20% maximum per ticker."
        )
        st.write(
            "Volatility sizing scales a position down when its trailing 20-session annualized volatility exceeds 20%. The correlation rule limits each group linked by correlations of at least 0.70 over 60 sessions to 30% of equity. Both caps applies volatility sizing first. Unused capital stays in cash."
        )
        st.write(
            "A daily low touching the stop triggers a simulated sale at the stop less 0.10% of the opening price. Actual fills can be worse. Other exits use the close. Each side costs 0.05%. Sharpe uses 252 sessions per year and zero cash interest, including inactive sessions."
        )
        st.write(
            "These are retrospective experiments. Settings here do not affect the separate forward paper account."
        )
    st.subheader("All scenarios")
    table = df.drop(columns=["Equity", "Worst"]).rename(
        columns={
            "Stop": "Stop %",
            "End": "Ending USD",
            "Exposure": "Avg exposure",
            "Trades": "Round trips",
            "Stops": "Stop exits",
            "Halted": "Halt date",
        }
    )
    st.dataframe(
        table.style.format(
            {
                "Ending USD": "${:,.2f}",
                "Fees": "${:,.2f}",
                "Net": "{:.2%}",
                "Volatility": "{:.2%}",
                "Drawdown": "{:.2%}",
                "Avg exposure": "{:.2%}",
                "Sharpe": "{:.2f}",
            },
            na_rep="—",
        ),
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Download all scenarios", table.to_csv(index=False), "risk_comparison.csv", "text/csv"
    )
