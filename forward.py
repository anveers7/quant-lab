"""Issue one forecast per ticker before the target opens, then score it once."""

from pathlib import Path

import pandas as pd

import paper
import simulation
from research.direction import BASE, MODELS, TICKERS, features, predict

FILE = Path(__file__).resolve().parent / "reports/forward.csv"
NAMES = MODELS + [BASE]
FIELDS = ["AsOf", "Target", "IssuedUTC", "Ticker", *NAMES, "Actual"]


def calendar():
    import exchange_calendars as xc

    return xc.get_calendar("XNYS")


def session_pair(now, cal):
    local = now.tz_convert("America/New_York")
    day = local.tz_localize(None).normalize()
    if local.hour < 17:
        day -= pd.Timedelta(days=1)
    close = cal.date_to_session(day, direction="previous")
    return close, cal.next_session(close)


def forecast(series):
    x, y = features(series)
    return predict(x, y, len(x) - 1, len(x)).iloc[0].to_dict()


def update(history, prices, now, cal, estimate=forecast):
    close, target = session_pair(now, cal)
    paper.validate(prices)
    if prices.index[-1] != close or not prices.index.equals(
        cal.sessions_in_range(prices.index[0], close)
    ):
        raise ValueError("Missing or unexpected sessions. Keep previous publication.")
    out = history.copy()
    if out.duplicated(["Ticker", "Target"]).any():
        raise ValueError("Duplicate forecasts")
    for idx, row in out[out.Actual.isna()].iterrows():
        day = pd.Timestamp(row.Target)
        start = pd.Timestamp(row.AsOf)
        if day > close:
            continue
        if day != cal.next_session(start) or pd.Timestamp(row.IssuedUTC) >= cal.session_open(day):
            raise ValueError("Invalid forecast timing")
        s = prices[row.Ticker]
        out.at[idx, "Actual"] = int(s.loc[day] > s.loc[start])
    day = str(target.date())
    existing = out[out.Target == day]
    if len(existing):
        if set(existing.Ticker) != set(TICKERS):
            raise ValueError("Incomplete issue")
        return out
    if now >= cal.session_open(target):
        return out
    rows = []
    for ticker in TICKERS:
        probs = estimate(prices[ticker])
        if set(probs) != set(NAMES) or not all(0 <= p <= 1 for p in probs.values()):
            raise ValueError("Invalid probabilities")
        rows.append(
            dict(
                AsOf=str(close.date()),
                Target=day,
                IssuedUTC=now.isoformat(),
                Ticker=ticker,
                **probs,
                Actual=None,
            )
        )
    return pd.DataFrame(out.to_dict("records") + rows, columns=FIELDS)


def main():
    cal = calendar()
    history = pd.read_csv(FILE) if FILE.exists() else pd.DataFrame(columns=FIELDS)
    prices, bars = paper.download(with_bars=True)
    now = pd.Timestamp.now(tz="UTC").floor("s")
    result = update(history, prices, now, cal)
    if len(result) > len(history):
        finish = pd.Timestamp.now(tz="UTC").ceil("s")
        if finish >= cal.session_open(result.Target.iloc[-1]):
            raise ValueError("Missed forecast deadline")
        result.loc[result.index[len(history) :], "IssuedUTC"] = finish.isoformat()
    tmp = FILE.with_suffix(".tmp")
    result.to_csv(tmp, index=False, float_format="%.10f")
    simulation_tmp = simulation.prepare(pd.read_csv(tmp), bars, prices.index[-1], cal)
    simulation_tmp.replace(simulation.FILE)
    tmp.replace(FILE)
    print(f"{len(result)} ticker forecasts, {result.Actual.count()} resolved")


if __name__ == "__main__":
    main()
