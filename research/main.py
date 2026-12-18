"""Quantitative Trading Using Statistical and Machine Learning Models."""

import csv
import math
import random
import statistics as stats
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data"
COST = 0.0005  # five basis points each time we enter or exit


def load_prices():
    source = ROOT / "prices.csv"
    if source.exists():
        with source.open(encoding="utf-8-sig") as f:
            rows = [
                (date.fromisoformat(r["Date"]), float(r["Adj Close"])) for r in csv.DictReader(f)
            ]
        rows.sort()
        if len(rows) < 300 or len(set(d for d, p in rows)) != len(rows):
            raise ValueError("Supply at least 300 unique daily dates.")
        if any(not math.isfinite(p) or p <= 0 for d, p in rows):
            raise ValueError("Prices must be positive and finite.")
        return "Historical CSV", rows

    rng = random.Random(42)
    rows = []
    day, price = date(2020, 1, 1), 100
    while len(rows) < 1500:
        if day.weekday() < 5:
            price *= math.exp(rng.gauss(0.0002, 0.012))
            rows.append((day, price))
        day += timedelta(days=1)
    return "SIMULATED random walk", rows


def features(prices, t):
    # Only observations available by the close of day t.
    window = prices[t - 19 : t + 1]
    spread = stats.pstdev(window)
    z = (prices[t] - stats.mean(window)) / spread if spread else 0
    return [1, (prices[t] / prices[t - 1] - 1) * 100, (prices[t] / prices[t - 5] - 1) * 40, z]


def probability(weights, x):
    score = sum(w * v for w, v in zip(weights, x))
    return 1 / (1 + math.exp(-max(-40, min(40, score))))


def fit(samples):
    # Logistic regression by batch gradient descent.
    weights = [0.0] * 4
    for _ in range(100):
        gradient = [0.0] * 4
        for x, y in samples:
            error = probability(weights, x) - y
            for j in range(4):
                gradient[j] += error * x[j]
        for j in range(4):
            weights[j] -= 0.1 * gradient[j] / len(samples)
    return weights


def backtest(returns, positions, cost=COST):
    wealth = peak = 1.0
    previous = trades = 0
    worst = 0
    curve = []
    for r, position in zip(returns, positions, strict=True):
        change = abs(position - previous)
        trades += change
        wealth *= (1 - cost * change) * (1 + position * r)
        peak = max(peak, wealth)
        worst = min(worst, wealth / peak - 1)
        curve.append(wealth)
        previous = position
    return curve, worst, trades


def main():
    analyze(*load_prices())


def analyze(label, rows, output="results.csv"):
    prices = [p for d, p in rows]
    split = int(len(rows) * 0.7)

    # Signal at t, execution at t+1 close, return ends at t+2 close.
    def outcome(t):
        return prices[t + 2] / prices[t + 1] - 1

    training = [(features(prices, t), int(outcome(t) > 0)) for t in range(19, split - 2)]
    weights = fit(training)
    days = range(split, len(rows) - 2)
    test = [features(prices, t) for t in days]
    returns = [outcome(t) for t in days]
    probabilities = [probability(weights, x) for x in test]
    strategies = {
        "Buy and hold": [1] * len(test),
        "Mean reversion": [int(x[3] < -1) for x in test],
        "Logistic regression": [int(p > 0.5) for p in probabilities],
    }
    print(label, "| Test holding period", rows[split + 1][0], "to", rows[-1][0])
    print("Strategy              Net return   Max drawdown   Orders")
    curves = []
    for name, positions in strategies.items():
        curve, drawdown, orders = backtest(returns, positions)
        curves.append(curve)
        print(f"{name:21} {curve[-1] - 1:10.2%} {drawdown:14.2%} {orders:8}")
    with (ROOT / output).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Signal date",
                "Entry close date",
                "End date",
                "Asset return",
                "P(up)",
                "Mean reversion position",
                "ML position",
                *[name + " wealth" for name in strategies],
            ]
        )
        for i, t in enumerate(days):
            writer.writerow(
                [rows[t + k][0] for k in range(3)]
                + [
                    returns[i],
                    probabilities[i],
                    strategies["Mean reversion"][i],
                    strategies["Logistic regression"][i],
                ]
                + [c[i] for c in curves]
            )
    print("Saved", output)


if __name__ == "__main__":
    main()
