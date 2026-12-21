"""Display forward-only results separately from the historical experiments."""

from pathlib import Path

import pandas as pd
import streamlit as st

PATH = Path(__file__).resolve().parent / "reports/forward.csv"
MODELS = ["Logistic regression", "Random forest", "XGBoost", "Historical up rate"]


def metrics(records):
    resolved = records.dropna(subset=["Actual"])
    if resolved.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            dict(
                Model=m,
                Scored=len(resolved),
                Accuracy=((resolved[m] > 0.5) == resolved.Actual).mean(),
                Brier=((resolved[m] - resolved.Actual) ** 2).mean(),
            )
            for m in MODELS
        ]
    ).set_index("Model")


def show():
    st.title("Daily forecasts")
    st.caption("Forward test · Adjusted close to adjusted close · No orders placed")
    if not PATH.exists():
        st.info("Waiting for the first complete set of closing prices.")
        return
    data = pd.read_csv(PATH)
    last = data.iloc[-1]
    latest = data[data.Target == last.Target].set_index("Ticker")
    issued = pd.Timestamp(last.IssuedUTC).tz_convert("America/Toronto")
    target = pd.Timestamp(last.Target)
    st.subheader(f"Target session · {target:%d %b %Y}")
    st.caption(
        f"Prices through {last.AsOf} · Generated {issued:%d %b %Y at %H:%M %Z} · Yahoo Finance adjusted closes"
    )
    now = pd.Timestamp.now(tz="America/Toronto")
    if pd.notna(last.Actual):
        st.warning("Latest published forecast has settled. No newer forecast is available.")
    elif now.date() > target.date() or (now.date() == target.date() and now.hour >= 17):
        st.warning(
            "Target session has passed. Awaiting the closing data update. These probabilities are historical."
        )
    else:
        st.info(
            "Pending outcome. The next update after the target close will score these forecasts."
        )
    st.markdown("**Probability of a higher adjusted close**")
    st.dataframe(latest[MODELS].style.format("{:.2%}"), width="stretch")
    st.caption(
        "The historical up rate is the share of positive sessions in training. Values close to 50% indicate little directional preference."
    )
    st.subheader("Forecasts vs. outcomes")
    selected = st.selectbox("Results for", ["All securities", *latest.index])
    subset = data if selected == "All securities" else data[data.Ticker == selected]
    scored = metrics(subset)
    a, b, c = st.columns(3)
    a.metric("Target sessions", subset.Target.nunique(), border=True)
    b.metric("Scored forecasts", int(subset.Actual.count()), border=True)
    c.metric("Pending", int(subset.Actual.isna().sum()), border=True)
    if scored.empty:
        st.caption(
            "No settled forecasts yet. Accuracy and Brier scores appear after the first observed outcome."
        )
    else:
        st.dataframe(
            scored.style.format({"Accuracy": "{:.2%}", "Brier": "{:.4f}"}), width="stretch"
        )
        st.caption(
            "Each ticker and session counts once per model. Accuracy uses a cutoff above 50%. Lower Brier error is better. Securities on the same date can move together."
        )
    with st.expander("Forecast history"):
        view = subset.sort_values("Target", ascending=False, kind="stable").copy()
        view["Actual"] = view.Actual.map({1: "Up", 0: "Flat or down"}).fillna("Pending")
        st.dataframe(
            view.style.format({m: "{:.2%}" for m in MODELS}), hide_index=True, width="stretch"
        )
    st.download_button(
        "Download forecast history", subset.to_csv(index=False), "forward.csv", "text/csv"
    )
    st.caption(
        "[Update history](https://github.com/anveers7/quant-lab/actions/workflows/forecast.yml) · Daily retraining uses about five years of prices. The Predictions view remains a separate historical study."
    )
