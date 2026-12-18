"""Read-only market monitor. No ledger, positions or broker access."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

EASTERN = ZoneInfo("America/Toronto")
CODES = {"USD/CAD": "FXUSDCAD", "EUR/CAD": "FXEURCAD", "GBP/CAD": "FXGBPCAD"}
URL = "https://www.bankofcanada.ca/valet/observations/" + ",".join(CODES.values()) + "/json"
SYMBOLS = {
    "SPY": "AMEX",
    "QQQ": "NASDAQ",
    "AAPL": "NASDAQ",
    "MSFT": "NASDAQ",
    "NVDA": "NASDAQ",
    "GLD": "AMEX",
    "TLT": "NASDAQ",
}


def indicators(rows, code, today):
    """Validate dates and prices before calculating trailing averages."""
    records = [(r["d"], float(r[code]["v"])) for r in rows]
    df = pd.DataFrame(records, columns=["Date", "Rate"])
    df["Date"] = pd.to_datetime(df.Date, format="%Y-%m-%d", errors="raise")
    df = df.set_index("Date").sort_index()
    if (
        len(df) < 51
        or not df.index.is_unique
        or df.index.hasnans
        or df.index[-1].date() > today
        or not ((df.Rate > 0) & (df.Rate < float("inf"))).all()
        or df.index.to_series().diff().max() > pd.Timedelta(days=7)
    ):
        raise ValueError("Invalid observation series")
    for n in (20, 50):
        df[f"MA{n}"] = df.Rate.rolling(n).mean()
    return df


def signal(df, today):
    if (today - df.index[-1].date()).days > 4:
        return "Paused", None
    active = (df.MA20 > df.MA50).iloc[49:]
    changes = active[active != active.shift()].index
    return ("Long" if active.iloc[-1] else "Flat"), (
        changes[-1].date() if len(changes) > 1 else None
    )


@st.cache_data(ttl=300, max_entries=1, show_spinner=False)
def fetch():
    response = requests.get(URL, params={"recent": 120}, timeout=(3, 7))
    response.raise_for_status()
    return response.json()["observations"], datetime.now(EASTERN)


@st.fragment(run_every="5m")
def rates():
    st.subheader("Currency trend")
    pair = st.selectbox("Daily reference rate", list(CODES))
    today = datetime.now(EASTERN).date()
    try:
        rows, checked = fetch()
        df = indicators(rows, CODES[pair], today)
    except (requests.RequestException, ValueError, KeyError, TypeError, OverflowError):
        st.warning(
            "Daily rates unavailable or incomplete. Signal paused. Retrying in five minutes."
        )
        st.link_button(
            "View Bank of Canada rates",
            "https://www.bankofcanada.ca/rates/exchange/daily-exchange-rates/",
        )
        return
    state, change = signal(df, today)
    last = df.iloc[-1]
    st.caption(
        f"Bank of Canada · {df.index[-1]:%d %b %Y} observation · Feed checked {checked:%d %b %H:%M %Z} · Checks every 5 minutes while open"
    )
    if state == "Paused":
        st.warning("Latest observation is over four calendar days old. Signal paused.")
    cols = st.columns(4)
    cols[0].metric(
        pair, f"{last.Rate:.4f}", f"{last.Rate / df.Rate.iloc[-2] - 1:+.2%}", border=True
    )
    cols[1].metric("20-day mean", f"{last.MA20:.4f}", border=True)
    cols[2].metric("50-day mean", f"{last.MA50:.4f}", border=True)
    cols[3].metric("Simulated signal", state, border=True)
    if state != "Paused":
        st.caption(
            f"Last crossover on {change:%d %b %Y}."
            if change
            else "No crossover within the displayed window."
        )
    fig = go.Figure()
    for col, label, color in zip(
        df.columns, [pair, "20-day mean", "50-day mean"], ["#08766c", "#4767b2", "#ac6616"]
    ):
        fig.add_scatter(
            x=df.index[49:],
            y=df[col].iloc[49:],
            mode="lines",
            name=label,
            line=dict(color=color, width=2.5 if col == "Rate" else 1.6),
            hovertemplate="%{y:.4f}<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(
        hovermode="x unified",
        height=320,
        legend=dict(orientation="h", y=1.18),
        margin=dict(l=5, r=5, t=45, b=10),
        yaxis_tickformat=".4f",
    )
    st.plotly_chart(fig, config={"displaylogo": False})
    st.caption(
        f"Long means holding {pair[:3]} against CAD when the 20-observation mean exceeds the 50-observation mean. Flat means no exposure. The change compares the last two published rates. This rule is illustrative and sends no orders."
    )


def show():
    st.title("Market watch")
    st.caption(
        "Quotes may be delayed. The currency simulation uses daily observations and runs independently of the seven historical experiments."
    )
    ticker = (
        st.segmented_control(
            "Stocks and ETFs", list(SYMBOLS), default="SPY", selection_mode="single"
        )
        or "SPY"
    )
    exchange = SYMBOLS[ticker]
    url = f"https://www.tradingview.com/symbols/{exchange}-{ticker}/"
    options = dict(
        symbols=[[ticker, f"{exchange}:{ticker}|1D"]],
        chartOnly=False,
        width="100%",
        height=350,
        locale="en",
        colorTheme="light",
        autosize=False,
        showVolume=False,
        showMA=True,
        maLength=20,
        maLineColor="#4767b2",
        lineColor="#08766c",
        isTransparent=False,
    )
    st.iframe(
        f"""<!doctype html><html><body style="margin:0">
    <div class="tradingview-widget-container">
      <div class="tradingview-widget-container__widget"></div>
      <div class="tradingview-widget-copyright">
        <a href="{url}" target="_blank" rel="noopener noreferrer" style="font:13px Arial;color:#365da8">{ticker} chart by TradingView</a>
      </div>
      <script src="https://s3.tradingview.com/external-embedding/embed-widget-symbol-overview.js" async>{json.dumps(options)}</script>
    </div></body></html>""",
        height=390,
        alt=f"{ticker} price chart by TradingView",
    )
    st.caption(
        f"[Open {ticker} on TradingView]({url}) if the embedded chart is unavailable. Quote updates depend on the exchange and market hours."
    )
    st.divider()
    rates()
    st.caption(
        "[Source · Bank of Canada daily exchange rates](https://www.bankofcanada.ca/rates/exchange/daily-exchange-rates/) · Indicators calculated by Quant Lab."
    )
