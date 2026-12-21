"""Run directly in PyCharm or use python3 app.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
TEAL, BLUE, GOLD, RED = "#007766", "#3858ae", "#b37117", "#c94c44"
COLORS = [TEAL, BLUE, GOLD, RED, "#8557ad", "#2388ab", "#657180", "#984d7c"]
ASSETS = "SPY QQQ AAPL MSFT NVDA GLD TLT".split()


def read(path):
    return pd.read_csv(ROOT / "data" / path)


def chart(fig, height=335, fmt=None):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(t=16, b=8, l=10, r=15),
        hovermode="x unified",
        colorway=COLORS,
        font=dict(color="#34495e"),
        legend=dict(orientation="h", y=-0.15),
        separators=".,",
    )
    fig.update_yaxes(gridcolor="#e6ebef", tickformat=fmt)
    st.plotly_chart(fig, theme=None, config={"displaylogo": False, "scrollZoom": False})


def plot_lines(frame, fmt="$,.0f", height=335):
    fig = go.Figure()
    for name in frame:
        fig.add_scatter(
            x=frame.index,
            y=frame[name],
            name=name,
            mode="lines",
            line=dict(width=2.3),
            hovertemplate="%{y:" + fmt + "}<extra></extra>",
        )
    chart(fig, height, fmt)


def cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value, border=True)


def metrics(r, capital):
    wealth = (1 + r).cumprod()
    draw = wealth / wealth.cummax().clip(lower=1) - 1
    return pd.DataFrame(
        {
            "Final USD": wealth.iloc[-1] * capital,
            "Net return": wealth.iloc[-1] - 1,
            "Volatility": r.std() * np.sqrt(252),
            "Sharpe": np.sqrt(252) * r.mean() / r.std().replace(0, np.nan),
            "Drawdown": draw.min(),
        }
    )


def display_table(frame):
    formats = {
        c: (
            "{:,.2f}" if c in ("Sharpe", "Orders") else "${:,.2f}" if c == "Final USD" else "{:.2%}"
        )
        for c in frame
    }
    formats["Orders"] = "{:.0f}"
    st.dataframe(
        frame.style.format({k: v for k, v in formats.items() if k in frame}, na_rep="—"),
        width="stretch",
    )
    st.download_button("Export table · CSV", frame.to_csv().encode(), "comparison.csv", "text/csv")


def portfolio(r, capital, name):
    peers = st.multiselect(
        "Compare with",
        [c for c in r if c != name],
        default=[c for c in ["SPY only", "Minimum variance"] if c != name],
    )
    window = st.segmented_control(
        "Trailing sessions", ["63", "252", "All"], default="All", required=True
    )
    count = len(r) if window == "All" else int(window)
    part = r.tail(count)
    m = metrics(part, capital)
    row = m.loc[name]
    cards(
        [
            ("Ending value", f"${row['Final USD']:,.0f}"),
            ("Net return", f"{row['Net return']:.2%}"),
            ("Worst drawdown", f"{row.Drawdown:.2%}"),
            ("Sharpe", f"{row.Sharpe:.2f}"),
        ]
    )
    with st.container(border=True):
        st.subheader("Portfolio value · USD")
        start = "2023-12-11" if count == len(r) else r.index[-count - 1]
        growth = (1 + part[[name] + peers]).cumprod()
        growth.loc[start] = 1
        growth = growth.sort_index()
        plot_lines(growth * capital)
        st.caption(
            "Each window starts at your chosen capital and uses existing holdings and net returns."
        )
    with st.expander("Underwater periods"):
        plot_lines(growth / growth.cummax() - 1, ".1%", 240)
    st.subheader("All portfolios")
    display_table(m)


def markets():
    symbols = st.multiselect("Assets", ASSETS, default=["SPY", "QQQ", "GLD"])
    if not symbols:
        st.info("Select at least one asset.")
        return
    p = pd.DataFrame(
        {t: read(f"phase7_prices/{t}.csv").set_index("Date")["Adj Close"] for t in symbols}
    )
    start, end = st.select_slider("Date range", list(p.index), value=("2023-12-11", p.index[-1]))
    mode = st.radio("Scale", ["Growth of $100", "Adjusted close"], horizontal=True)
    part = p.loc[start:end]
    if len(part) < 2:
        st.info("Choose two different dates.")
        return
    plot_lines(part / part.iloc[0] * 100 if mode == "Growth of $100" else part, "$,.2f", 410)
    st.caption("USD adjusted closes from Yahoo Finance. Data ends December 11, 2026.")
    display_table(
        pd.DataFrame(
            {
                "Return": part.iloc[-1] / part.iloc[0] - 1,
                "Annual volatility": part.pct_change().std() * np.sqrt(252),
                "Drawdown": (part / part.cummax() - 1).min(),
            }
        )
    )


def allocation(name, capital):
    w = read("phase9_results/rebalances.csv")
    w = w[w.Strategy == name].set_index("Entry")
    day = st.select_slider("Rebalance close", list(w.index), value=w.index[-1])
    current = w.loc[day, ASSETS + ["Cash"]].astype(float).clip(lower=0)
    current = current[current > 1e-6].sort_values(ascending=False)
    a, b = st.columns([1, 1.25])
    with a:
        fig = go.Figure(
            go.Pie(
                labels=current.index,
                values=current,
                hole=0.64,
                marker_colors=COLORS,
                textinfo="label+percent",
                showlegend=False,
            )
        )
        chart(fig, 290)
    with b:
        st.write("Target allocation")
        st.dataframe(
            pd.DataFrame({"Weight": current, "USD": current * capital}).style.format(
                {"Weight": "{:.2%}", "USD": "${:,.2f}"}
            )
        )
    st.caption(
        "Dollar amounts apply the target to your chosen capital. Actual holdings drift between rebalances."
    )
    st.subheader("Efficient frontier")
    f = read("phase8_results/frontier.csv")
    fig = go.Figure(go.Scatter(x=f.Risk, y=f.Mean, mode="lines", line=dict(color=TEAL, width=3)))
    fig.update_xaxes(title="Annualized volatility", tickformat=".0%")
    fig.update_yaxes(title="Estimated annual mean")
    chart(fig, 275, ".0%")
    st.caption("Fixed initial estimates from December 8, 2023. The frontier excludes cash.")
    i = st.slider("Frontier point", 1, len(f), 20) - 1
    st.write(f"Target return {f.Mean[i]:.2%}  ·  Estimated risk {f.Risk[i]:.2%}")
    st.dataframe(f.iloc[[i]][ASSETS].style.format("{:.1%}"), hide_index=True)


def trade(prob, hold, band):
    invested = False
    lock = 0
    path = []
    for p in prob:
        if not invested and p > 0.5 + band:
            invested = True
            lock = hold
        elif invested and not lock and (p < 0.5 - band or (band == 0 and p == 0.5)):
            invested = False
        path.append(int(invested))
        lock = max(lock - 1, 0)
    return np.array(path)


def models(capital):
    d = read("phase4_predictions.csv").set_index("End")
    st.caption(
        "S&P 500 price index, excluding dividends. Adjust execution rules on fixed Phase 4 predictions."
    )
    a, b, c = st.columns(3)
    hold = a.slider("Minimum sessions", 1, 20, 5)
    band = b.slider("Probability band ± pp", 0, 20, 0) / 100
    fee = c.slider("Basis points per order", 0, 25, 5) / 10000
    st.write(
        f"Buy above {50 + 100 * band:.0f}% · Exit "
        + ("below " if band else "at or below ")
        + f"{50 - 100 * band:.0f}% after the minimum hold."
    )
    r = pd.DataFrame(index=d.index)
    orders = {}
    for label in ["Buy and hold", "Logistic regression", "Decision tree", "Random forest"]:
        pos = trade(d[label], hold, band)
        switches = np.abs(np.diff(pos, prepend=0))
        r[label] = (1 - fee * switches) * (1 + pos * d.Return) - 1
        orders[label] = switches.sum()
    plot_lines((1 + r).cumprod() * capital)
    m = metrics(r, capital)
    m["Orders"] = pd.Series(orders)
    display_table(m)
    st.caption("Repeated tuning on these dates is exploratory. No trades are submitted.")


@st.cache_data(show_spinner=False)
def paths(series, days):
    rng = np.random.default_rng(42)
    ret = np.log1p(series.to_numpy())
    results = []
    for _ in range(40):
        start = rng.integers(len(ret), size=(250, days // 21, 1))
        ids = ((start + np.arange(21)) % len(ret)).reshape(250, days)
        w = np.exp(ret[ids].cumsum(axis=1))
        dd = w / np.maximum(1, np.maximum.accumulate(w, axis=1)) - 1
        results.append(np.column_stack([w[:, -1], dd.min(axis=1)]))
    return np.vstack(results)


def risk(r, name, capital):
    confidence = st.radio(
        "Daily confidence", [95, 99], format_func=lambda v: f"{v}%", horizontal=True
    )
    losses = -r[name]
    var = losses.quantile(confidence / 100)
    tail = losses[losses >= var]
    cards(
        [
            ("Daily VaR", f"${var * capital:,.0f}"),
            ("Daily CVaR", f"${tail.mean() * capital:,.0f}"),
            ("Tail observations", len(tail)),
        ]
    )
    st.caption("VaR is the historical loss threshold. CVaR averages losses at or above it.")
    st.subheader("Stress test · ending holdings")
    shock = read("phase9_results/stress.csv").set_index("Strategy").loc[name]
    st.dataframe(
        pd.DataFrame({"Shock return": shock, "Change in USD": shock * capital}).style.format(
            {"Shock return": "{:.2%}", "Change in USD": "${:,.2f}"}
        )
    )
    with st.expander("Hypothetical price changes"):
        st.dataframe(
            read("phase9_results/assumed_shocks.csv").set_index("Scenario").style.format("{:.0%}")
        )
    st.subheader("Monte Carlo · 10,000 paths")
    days = st.segmented_control("Sessions", [63, 126, 252], default=252, required=True)
    sim = paths(r[name], days)
    values = sim[:, 0] * capital
    cards(
        [
            ("Median ending value", f"${np.median(values):,.0f}"),
            ("Ended below start", f"{(values < capital).mean():.2%}"),
            ("Drawdown ≥ 20%", f"{(sim[:, 1] <= -0.2).mean():.2%}"),
        ]
    )
    fig = go.Figure(go.Histogram(x=values, nbinsx=70, marker_color=TEAL))
    fig.add_vline(x=capital, line_dash="dash", line_color=RED)
    fig.update_xaxes(tickformat="$,.0f", title="Ending USD")
    chart(fig, 300)
    st.caption(
        "21-session blocks of historical net returns, sampled with replacement. The red line marks starting capital. Frequencies describe this sample only."
    )


def controls():
    import daily
    import paper
    import schedule_mac as mac

    with st.container(border=True):
        st.subheader("Daily updates")
        enabled = mac.active()
        st.write("🟢 Scheduled" if enabled else "Manual mode")
        st.caption(
            "Weekdays at 5:30 and 7:30 PM Mac local time. The second check catches delayed feeds. No duplicate fills or unchanged-day alerts. Keep your Mac signed in."
        )
        left, right = st.columns(2)
        if left.button(
            "Disable daily updates" if enabled or mac.FILE.exists() else "Enable daily updates"
        ):
            try:
                if enabled or mac.FILE.exists():
                    mac.disable()
                else:
                    mac.enable()
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        if right.button("Test notification"):
            result = daily.notify("Test successful · Virtual account only")
            st.info(f"{result}. If no banner appears, review macOS notification permissions.")
        st.caption(
            "Notifications show virtual equity, daily P&L, fills and risk status on your Mac. Enabling installs a local LaunchAgent. Disabling preserves your account."
        )
        with st.expander("Update history and diagnostics"):
            st.code(str(paper.HOME))
            log = daily.history()
            if log:
                st.dataframe(pd.DataFrame(log), hide_index=True)
                st.download_button(
                    "Export updates", pd.DataFrame(log).to_csv(index=False), "updates.csv"
                )
            else:
                st.write("No checks yet. Select Update through latest close to run one.")
            if st.button("Reload ledger"):
                st.rerun()


def paper_page():
    import paper

    mode = st.radio("Account mode", ["Historical replay", "Forward paper account"], horizontal=True)
    if mode == "Historical replay":
        st.info(
            "Practice on 100 past sessions through December 16, 2026. This preview never changes your account."
        )
        left, right = st.columns([1, 2])
        amount = left.number_input("Practice capital · USD", 100, 100000000, 10000, 100)
        steps = right.slider("Sessions elapsed", 0, 100, 100)
        s = paper.replay(amount, steps)
    else:
        s = paper.account()
        st.caption(
            "Virtual USD only. Choose manual or scheduled checks. Refresh after 5 pm Toronto time to include today’s close. Missed sessions are simulated in order."
        )
        amount = (
            st.number_input("Virtual starting balance · USD", 100, 100000000, 10000, 100)
            if not s
            else None
        )
        if st.button(
            "Start virtual account" if not s else "Update through latest close", type="primary"
        ):
            try:
                with st.spinner("Checking all seven closing price histories…"):
                    if s:
                        import daily

                        result = daily.update()
                        st.session_state["notice"] = result["Status"] + " · " + result["Summary"]
                    else:
                        paper.account(paper.download(), amount)
                        st.session_state["notice"] = "Virtual ledger saved."
                st.rerun()
            except Exception as exc:
                st.error(f"Update failed. Last committed balance preserved. {exc}")
        if "notice" in st.session_state:
            msg = st.session_state.pop("notice")
            (st.error if msg.startswith("Error") else st.success)(msg)
        if not s:
            st.caption(
                "Already using Phase 11? See README.md to carry over the ledger before starting."
            )
            st.write(
                "Start at the latest completed close. The first simulated fills require a later close. No broker connection or real money is involved."
            )
            rules()
            return
    if mode == "Forward paper account":
        controls()
    daily = pd.DataFrame(s["daily"]).set_index("Date")
    last = daily.iloc[-1]
    st.caption(
        f"Ledger through {daily.index[-1]}  ·  Started {daily.index[0]}  ·  {len(s['orders'])} simulated fills"
    )
    cards(
        [
            ("Equity", f"${last.Equity:,.2f}"),
            ("Daily P&L", f"${last.PnL:,.2f}"),
            ("Since start", f"{last.Equity / s['capital'] - 1:+.2%}"),
            ("Cash", f"${last.Cash:,.2f}"),
        ]
    )
    if s["halted"]:
        st.warning(
            "Drawdown halt. Exit queued for next close."
            if s["pending"] is not None
            else "Drawdown halt. The account stays in cash."
        )
    elif s["pending"] is not None:
        st.info("Target weights queued for the next available close. No immediate fill.")
    else:
        st.caption(
            f"Hold current positions  ·  Worst drawdown {daily.Drawdown.min():.2%}  ·  Fees ${daily.Fees.sum():,.2f}"
        )
    if len(daily) > 1:
        plot_lines(
            daily[["Equity", "SPY"]].rename(
                columns={"Equity": "Paper account", "SPY": "SPY benchmark"}
            ),
            "$,.2f",
            280,
        )
    holdings, orders, history = st.tabs(["Positions & signals", "Order history", "Daily ledger"])
    with holdings:
        values = np.array(s["values"] + [s["cash"]])
        h = pd.DataFrame(
            {"Value USD": values, "Current weight": values / last.Equity},
            index=paper.TICKERS + ["Cash"],
        )
        if s["pending"] is not None:
            targets = np.array(s["pending"] + [1 - sum(s["pending"])])
            h["Next target"] = targets
            h["Signal"] = np.where(
                targets > values / last.Equity + 1e-6,
                "Buy",
                np.where(targets < values / last.Equity - 1e-6, "Sell", "Hold"),
            )
            h.loc["Cash", "Signal"] = "Reserve"
        else:
            h["Signal"] = "Hold"
        st.dataframe(
            h.style.format(
                {k: "${:,.2f}" if k == "Value USD" else "{:.2%}" for k in h if k != "Signal"}
            ),
            width="stretch",
        )
    with orders:
        if s["orders"]:
            trades = pd.DataFrame(s["orders"])
            st.dataframe(
                trades.iloc[::-1].style.format({"USD": "${:,.2f}", "Fee": "${:.4f}"}),
                hide_index=True,
            )
            st.download_button("Export orders", trades.to_csv(index=False), "paper_orders.csv")
        else:
            st.write("No simulated fills yet.")
    with history:
        st.dataframe(
            daily.iloc[::-1].style.format(
                {k: "{:.2%}" if k == "Drawdown" else "${:,.2f}" for k in daily}
            )
        )
        st.download_button("Export daily ledger", daily.to_csv(), "paper_ledger.csv")
    rules()


def rules():
    with st.expander("Trading rules and assumptions"):
        st.write(
            "Minimum variance uses 756 returns, rebalances every 63 sessions, targets 5% cash and caps each asset at 30% at rebalance. Weights drift afterward. A 10% closing drawdown queues an exit for the following close, so losses can exceed 10%. The account then remains in cash."
        )
        st.write(
            "Yahoo Finance adjusted closes simulate total returns in USD. Orders are virtual dollar amounts. Each purchase or sale costs 0.05%. Cash earns zero. The SPY benchmark starts at the same first fill. No taxes, FX or additional slippage. Historical dashboard pages remain frozen at the local snapshot."
        )


def main():
    st.set_page_config(
        page_title="Quant Lab",
        layout="wide",
        initial_sidebar_state="expanded"
        if (ROOT / "data/phase9_results/daily.csv").exists()
        else "collapsed",
    )
    st.markdown(
        """<style>.block-container{padding-top:4rem;max-width:1160px}
    [data-testid="stSidebar"]{background:rgba(78,142,152,.08)}
    [data-testid="stMetricValue"]{font-weight:620;font-variant-numeric:tabular-nums}
    h1,h2,h3{letter-spacing:-.035em}</style>""",
        unsafe_allow_html=True,
    )
    from summary import explore

    pages = ["Research"]
    if (ROOT / "data/phase9_results/daily.csv").exists():
        r = read("phase9_results/daily.csv").set_index("End")
        pages += ["Portfolio", "Markets", "Allocation", "Model lab", "Risk"]
        if (ROOT / "data/replay.csv").exists():
            pages += ["Paper trading"]
    with st.sidebar:
        st.title("Quant Lab")
        st.caption("QUANTITATIVE RESEARCH")
        if len(pages) == 1:
            st.caption("753 holding intervals · 7 experiments")
            st.markdown("[Source and methods](https://github.com/anveers7/quant-lab)")
            st.caption("Historical simulation · No live orders")
        page = (
            st.radio("Workspace", pages, label_visibility="collapsed")
            if len(pages) > 1
            else "Research"
        )
        st.divider()
        capital = (
            st.number_input("Starting capital · USD", 100, 100000000, 10000, 100)
            if page not in ("Markets", "Paper trading", "Research")
            else 10000
        )
        name = (
            st.selectbox("Portfolio", list(r), index=1)
            if page in ("Portfolio", "Risk", "Allocation")
            else None
        )
        if len(pages) > 1:
            st.caption("Local simulation · No live orders")
    if page == "Research":
        view = st.segmented_control(
            "Dashboard",
            [
                "Backtests",
                "Market watch",
                "Predictions",
                "Daily forecasts",
                "Paper portfolio",
                "Risk lab",
                "Model study",
                "Trade study",
            ],
            default="Backtests",
            label_visibility="collapsed",
        )
        if view == "Trade study":
            from strategy_view import show

            show()
        elif view == "Model study":
            from study_view import show

            show()
        elif view == "Risk lab":
            from risk_view import show

            show()
        elif view == "Paper portfolio":
            from paper_view import show

            show()
        elif view == "Daily forecasts":
            from forward_view import show

            show()
        elif view == "Predictions":
            from predictions import show

            show()
        elif view == "Market watch":
            from market_watch import show

            show()
        else:
            explore(st)
        return
    if page == "Paper trading":
        st.caption("QUANT LAB    /    SIMULATION ONLY")
        st.title("Paper trading")
        paper_page()
        return
    st.caption(
        "HISTORICAL RESEARCH     /     "
        + ("2016 – 2026" if page == "Markets" else "11 DEC 2023 – 11 DEC 2026")
    )
    st.title(
        {
            "Portfolio": "Portfolio performance",
            "Markets": "Market history",
            "Allocation": "Capital allocation",
            "Model lab": "Strategy comparison",
            "Risk": "Portfolio risk",
        }[page]
    )
    if name:
        st.markdown(f"**{name}**  ·  63 sessions between rebalances  ·  0.05% per dollar traded")
    if page == "Portfolio":
        portfolio(r, capital, name)
    elif page == "Markets":
        markets()
    elif page == "Allocation":
        allocation(name, capital)
    elif page == "Model lab":
        models(capital)
    else:
        risk(r, name, capital)
    st.divider()
    st.caption(
        "Historical estimates · USD · Zero cash rate · No taxes or currency conversion · 252 sessions per year"
    )


if __name__ == "__main__":
    if not st.runtime.exists():
        from streamlit.web import cli

        sys.argv = [
            "streamlit",
            "run",
            str(Path(__file__).resolve()),
            "--global.developmentMode=false",
            "--server.address=127.0.0.1",
            "--browser.gatherUsageStats=false",
            "--server.fileWatcherType=none",
            "--theme.base=light",
            "--theme.primaryColor=#007766",
        ]
        sys.exit(cli.main())
    main()
