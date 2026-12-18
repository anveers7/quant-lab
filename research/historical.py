"""Run this file in PyCharm to download and analyse S&P 500 closes."""

import csv
import math
from datetime import date
from statistics import mean, stdev
from urllib.error import URLError
from urllib.request import urlopen

import main

SOURCE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500"
CACHE = main.ROOT / "SP500.csv"


def parse(text):
    reader = csv.reader(text.lstrip("\ufeff").splitlines())
    if next(reader, [])[1:] != ["SP500"]:
        raise ValueError("Expected FRED CSV with date and SP500 columns")
    rows = sorted((date.fromisoformat(d), float(v)) for d, v in reader if v not in ("", "."))
    if len(rows) < 300 or len(set(d for d, p in rows)) != len(rows):
        raise ValueError("Need at least 300 observations with unique dates")
    if any(p <= 0 or not math.isfinite(p) for d, p in rows):
        raise ValueError("Invalid index level")
    return rows


def indicators(rows):
    prices, returns = [], []
    for day, price in rows:
        if prices:
            returns.append(price / prices[-1] - 1)
        prices.append(price)
        short = mean(prices[-20:]) if len(prices) >= 20 else None
        long = mean(prices[-50:]) if len(prices) >= 50 else None
        risk = stdev(returns[-20:]) * math.sqrt(252) if len(returns) >= 20 else None
        yield day, price, returns[-1] if returns else None, short, long, risk


def run():
    if CACHE.exists():
        rows = parse(CACHE.read_text(encoding="utf-8"))
        print("Using saved SP500.csv")
    else:
        try:
            with urlopen(SOURCE, timeout=25) as response:
                raw = response.read().decode("utf-8")
            rows = parse(raw)
        except (URLError, OSError, ValueError) as error:
            raise SystemExit(f"{error}. Save {SOURCE} as data/SP500.csv and rerun.")
        CACHE.write_text(raw, encoding="utf-8")
    data = list(indicators(rows))
    with (main.ROOT / "indicators.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["Date", "Close", "Daily return", "MA20", "MA50", "Annualized volatility 20d"]
        )
        writer.writerows(data)
    d, price, change, short, long, risk = data[-1]
    print(f"{len(rows)} closes from {rows[0][0]} through {d}")
    print(
        f"Close {price:.2f} | Return {change:.2%} | MA20 {short:.2f} | MA50 {long:.2f} | Volatility {risk:.2%}"
    )
    main.analyze("S&P 500 price index (no dividends)", rows, "historical_results.csv")


if __name__ == "__main__":
    run()
