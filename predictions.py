"""Read only the public, derived forecast table."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PATH = Path(__file__).resolve().parent / "reports/direction.csv"
BASE = "Historical up rate"


def stance(probability, threshold):
    return "Long" if probability >= threshold / 100 else "Flat"


def show():
    table = pd.read_csv(PATH, parse_dates=["AsOf", "Start"])
    st.title("Next-session direction")
    st.caption(
        f"Historical snapshot · Prices through {table.AsOf.iloc[0]:%d %b %Y} · Frozen independently of Market watch"
    )
    ticker = st.segmented_control("Security", list(table.Ticker.unique()), default="SPY") or "SPY"
    scores = table[table.Ticker == ticker].set_index("Model")
    left, right = st.columns(2)
    model = left.selectbox(
        "Forecast model", scores.drop(index=BASE).index.tolist(), key="direction_model"
    )
    threshold = right.slider("Simulated long threshold (%)", 51, 75, 55)
    row = scores.loc[model]
    ref = scores.loc[BASE]
    st.subheader(f"{ticker}  ·  {model}")
    cols = st.columns(4)
    cols[0].metric("Probability of rise", f"{row.Up:.2%}", border=True)
    cols[1].metric("Flat or lower", f"{1 - row.Up:.2%}", border=True)
    cols[2].metric("Distance from 50%", f"{abs(row.Up - 0.5) * 100:.2f} pp", border=True)
    cols[3].metric("Simulated position", stance(row.Up, threshold), border=True)
    st.caption(
        f"Long at {threshold}% or higher, otherwise flat. Distance from 50% measures how strongly the model leans in one direction. It does not measure reliability. No orders are sent."
    )
    st.divider()
    st.subheader("How often was the direction right?")
    st.write(
        f"Across {row.Sessions} test sessions, {model} got **{row.Accuracy:.2%}** right versus **{ref.Accuracy:.2%}** for the baseline ({100 * (row.Accuracy - ref.Accuracy):+.2f} percentage points)."
    )
    st.caption(
        "Accuracy always uses a 50% cutoff. Changing the simulated position threshold leaves these scores unchanged."
    )
    blocks = scores.filter(regex="^Block")
    fig = go.Figure()
    for name, color in [(model, "#08766c"), (BASE, "#7887b3")]:
        fig.add_bar(
            name=name,
            x=[str(i) for i in range(1, 9)],
            y=blocks.loc[name].astype(float).tolist(),
            marker_color=color,
            hovertemplate="%{y:.2%}<extra>%{fullData.name}</extra>",
        )
    fig.add_hline(y=0.5, line_dash="dot", line_color="#657581")
    fig.update_layout(
        barmode="group",
        height=315,
        margin=dict(l=0, r=0, t=45, b=0),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.22),
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        xaxis=dict(title="63-session test block · earliest to latest", type="category"),
    )
    st.plotly_chart(fig, config={"displaylogo": False})
    st.subheader("Model comparison")
    st.dataframe(
        scores[["Up", "Accuracy", "Brier"]]
        .rename(columns={"Up": "Snapshot P(up)"})
        .style.format({"Snapshot P(up)": "{:.2%}", "Accuracy": "{:.2%}", "Brier": "{:.4f}"}),
        width="stretch",
    )
    n = int((scores.drop(index=BASE).Brier < ref.Brier).sum())
    st.caption(
        f"{n} of 3 models had lower Brier error than the historical up rate for {ticker}. Lower scores indicate better probability estimates."
    )
    with st.expander("Method and limitations"):
        st.write(
            f"At each close, the target is whether the next adjusted close is higher. The first test forecast was made on {row.Start:%d %b %Y}. The final scored outcome was on {row.AsOf:%d %b %Y}. The snapshot forecast is excluded from scoring."
        )
        st.write(
            "Features use 1-, 5- and 20-session returns, 20-session volatility and the gap to the 50-session average. Models refit on expanding histories every 63 sessions. The baseline uses the fraction of positive days in each training window. The final forecast uses all known labels."
        )
        st.write(
            "The historical sample was reused during development. The probabilities are uncalibrated. These tests measure direction and probability error, not returns after trading costs."
        )
    st.download_button(
        "Download all forecast summaries",
        table.to_csv(index=False),
        "quant_lab_forecasts.csv",
        "text/csv",
    )
