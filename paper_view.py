"""Read-only public paper portfolio."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulation import FILE, START


def show():
    state = json.loads(FILE.read_text())
    sessions = state["sessions"]
    pending = state["pending"]
    st.title("Paper portfolio")
    st.caption("SIMULATION ONLY  ·  Starting balance $10,000 USD  ·  No brokerage connection")
    if state["halted"]:
        st.warning("Trading paused. Closing drawdown reached 10%. Further plans stay in cash.")
    last = sessions[-1] if sessions else None
    panels = st.columns(4)
    panels[0].metric("Settled equity", f"${state['capital']:,.2f}", border=True)
    panels[1].metric("Last session P&L", f"${last['net']:,.2f}" if last else "Pending", border=True)
    panels[2].metric("Total return", f"{state['capital'] / START - 1:+.2%}", border=True)
    panels[3].metric("Fees paid", f"${sum(row['fees'] for row in sessions):,.2f}", border=True)
    if pending:
        day = pd.Timestamp(pending["target"])
        created = pd.Timestamp(pending["created"]).tz_convert("America/Toronto")
        orders = pending["orders"]
        total = sum(orders.values())
        allocation = " · ".join(f"{t}  ${value:,.2f}" for t, value in orders.items()) or "Cash only"
        st.subheader(f"Session plan · {day:%d %b %Y}")
        st.caption(f"Locked {created:%d %b at %H:%M %Z} · Pending settlement")
        now = pd.Timestamp.now(tz="America/Toronto")
        if now.date() > day.date() or (now.date() == day.date() and now.hour >= 17):
            st.warning("The planned session has ended. Waiting for a verified closing update.")
        st.markdown(f"**{allocation}**")
        st.write(
            f"**${total:,.2f}** allocated · **${state['capital'] - total:,.2f}** unallocated before fees"
        )
        scores = pd.Series(pending["scores"]).sort_values(ascending=True)
        labels = [
            f"{v:.2%}   ·   ${orders[t]:,.0f}" if t in orders else f"{v:.2%}"
            for t, v in scores.items()
        ]
        chart = go.Figure(
            go.Bar(
                y=scores.index,
                x=scores.values,
                orientation="h",
                marker_color=["#00786e" if t in orders else "#8396b9" for t in scores.index],
                text=labels,
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y} · %{x:.2%}<extra></extra>",
            )
        )
        chart.add_vline(
            x=0.55,
            line_dash="dot",
            line_color="#b46c2e",
            annotation_text="55% threshold",
            annotation_position="top",
        )
        chart.update_layout(
            height=300,
            margin=dict(t=32, l=4, r=12, b=4),
            xaxis=dict(tickformat=".0%", range=[0, 1.15], tickvals=[0, 0.25, 0.5, 0.75, 1]),
            yaxis=dict(automargin=True),
        )
        st.plotly_chart(chart, config={"displaylogo": False})
        st.caption(
            "Bars show the average probability of a higher adjusted close across logistic regression, random forest and XGBoost. Green bars show planned virtual positions."
        )
    else:
        st.info("No new pre-open plan is available. The simulation stays in cash between sessions.")
    with st.expander("Trading rules and risk limits"):
        st.write(
            "At least 55% qualifies. Qualifying tickers split up to 80% of settled equity, capped at 20% per ticker. No leverage or short selling. The remaining cash earns zero."
        )
        st.write(
            "We model fractional purchases at the session open and sales at the close, charging 0.05% on each side. The forecast covers close to close, so the simulated trade excludes the overnight move. Taxes, spread and slippage are omitted."
        )
        st.write(
            "A 10% decline from peak settled equity halts future entries. This is a closing check, so a larger loss is possible. Sessions without a saved plan are skipped."
        )
    st.subheader("Settled sessions")
    if not sessions:
        st.info(
            "No completed sessions yet. The first verified close will add the trade results and equity chart."
        )
        return
    daily = pd.DataFrame(
        [
            {
                "Session": s["target"],
                "Positions": len(s["trades"]),
                "P&L": s["net"],
                "Fees": s["fees"],
                "Equity": s["end"],
                "Drawdown": s["drawdown"],
            }
            for s in sessions
        ]
    )
    fig = go.Figure(
        go.Scatter(
            x=daily.Session,
            y=daily.Equity,
            mode="lines+markers",
            line_color="#00786e",
            hovertemplate="%{x} · %{y:$,.2f}<extra></extra>",
        )
    )
    fig.add_hline(y=START, line_dash="dot")
    fig.update_layout(
        height=260, yaxis_tickformat="$,.2f", xaxis_type="category", margin=dict(l=0, t=8, b=8, r=8)
    )
    st.plotly_chart(fig, config={"displaylogo": False})
    money = {
        key: "${:,.2f}" for key in ("P&L", "Fees", "Equity", "Entry USD", "Exit USD", "Net P&L")
    }
    st.dataframe(
        daily.iloc[::-1].style.format({**money, "Drawdown": "{:.2%}"}),
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Download daily P&L", daily.to_csv(index=False), "simulation_daily.csv", "text/csv"
    )
    trades = pd.DataFrame(
        [{"Session": s["target"], **trade} for s in sessions for trade in s["trades"]]
    )
    if not trades.empty:
        st.subheader("Completed round trips")
        st.dataframe(trades.iloc[::-1].style.format(money), hide_index=True, width="stretch")
        st.download_button(
            "Download trades", trades.to_csv(index=False), "simulation_trades.csv", "text/csv"
        )
