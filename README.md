# Quant Lab

[Open the interactive dashboard](https://anveers7-quant-lab.streamlit.app/) · Explore seven historical experiments in your browser.

**Does trading less improve a machine learning strategy after costs?**

A decision tree trained on the S&P 500 price index made 165 orders in three years. Requiring five sessions between entry and the earliest sale cut that count to 109. Net return rose from 43.68% to 54.94%. The apparently promising rule beat buy-and-hold on just **one of seven** separately tested securities.

![Each asset compared against its own buy-and-hold return](docs/cross_asset.png)

The index excludes dividends. The seven security tests use adjusted prices and refit the model on each asset. They share market dates and several holdings. This comparison tests transfer across assets, with no claim of independent confirmation.

## Risk lab

The [16 historical scenarios](reports/risk_study.json) lost money and triggered the 10% portfolio halt during the 504 sessions ending December 18, 2026. The equal-sizing reference lost 7.44%. Adding a 2% intraday stop reduced that loss to 2.06% in this sample. Selecting the best result after examining the same dates is exploratory.

Each rule uses identical pre-open signals from the three direction models, trained in eight expanding blocks of 63 sessions. They use adjusted closes only through the previous session. Trading uses the next session’s open, low and close. The baseline uses the paper account’s 55% threshold, 20% individual cap, 80% overall cap and 0.05% cost per side. Unlike the forward account, historical models refit at block boundaries.

- **Volatility cap** multiplies each initial weight by the smaller of one and 20% divided by trailing 20-session annualized volatility.
- **Correlation cap** groups eligible securities connected by 60-session return correlations of 0.70 or higher. Each connected group is scaled down proportionally to at most 30% of equity.
- **Both caps** applies the volatility rule before the group rule. Unallocated cash earns zero.
- **Stops** use 1%, 2%, 3% or no intraday stop. If the low reaches the stop, the assumed sale price is the stop minus 0.10% of the opening price. Daily bars cannot establish actual fills. A loss of at least 10% from peak settled equity stops all future trades. Annualized Sharpe includes days in cash.

Run `python run.py risk` to download and cache five years of Yahoo Finance bars under ignored `data/risk_inputs/` and generate a separate aggregate report. New downloads can change the sample. The workflow leaves this historical report frozen. The controls never alter the paper ledger.

## Paper portfolio

A public $10,000 simulation starts with the December 21, 2026 session. Open **Paper portfolio** to see the locked plan and settled results. The daily workflow updates the [public simulation ledger](reports/simulation.json) and forecasts in one commit. The local virtual account and its SQLite database remain separate.

Before the target opens, average logistic regression, random forest and XGBoost probabilities equally. A score of 55% or more qualifies. Each qualifying ticker receives the smaller of 20% of settled capital or an equal share of 80%, rounded down to cents. The remaining cash earns zero. These are illustrative settings and have not been optimized.

The simulation uses fractional dollar positions from the open to the close, charging 0.05% per side on transacted value. Unlike the close-to-close forecast, simulated returns omit the overnight move. No slippage, taxes or spreads are included. A closing drawdown of at least 10% halts future entries, without limiting losses within a session. No trades are reconstructed for missed plans. Failed downloads leave published results unchanged. Run `python run.py forward` to update a local copy.

## Daily forecasts

The [daily workflow](https://github.com/anveers7/quant-lab/actions/workflows/forecast.yml) checks Yahoo Finance adjusted closes at 23:23 UTC Monday through Friday and retries at 03:23 UTC Tuesday through Saturday. GitHub may delay a run. The [forecast history](reports/forward.csv) contains model estimates and binary outcomes only. Each row is one ticker and target session. An empty Actual means pending, 1 means up, and 0 means unchanged or down.

The program uses the NYSE calendar, waits until 5 pm New York time before accepting the day’s close, and requires complete, aligned histories. It refits the three models in the Predictions study and the historical up-rate baseline on a rolling five-year feed. A forecast must finish before the next session opens. Missing forecasts stay missing. The first successful update after a target closes labels its outcome once using both adjusted prices from the same download. Prior probabilities never change. A failed fetch leaves the previous report in place.

Run `python run.py forward` locally with the project dependencies to refresh the local CSV. No brokerage credentials or account database are used. The historical Predictions sample is excluded from the forward scorecard.

## Predictions

Select **Predictions** to compare logistic regression, random forest and XGBoost for each of the seven securities. This is a historical next-session forecast from the December 16, 2026 close. Market watch does not update it. The threshold slider changes the hypothetical long or flat position only.

Eight consecutive 63-session test blocks cover 504 outcomes per security. Each block uses only labels known by its first close. The baseline predicts the expanding training sample’s up-day frequency. Of 21 model and security combinations, four improved on its Brier score (mean squared probability error). Three were on AAPL and one on GLD. These exploratory results do not establish profitability.

To regenerate [the summary](reports/direction.csv), supply a private `data/replay.csv` with Date and the seven adjusted-close columns described in [Reproduction](docs/reproduction.md), ordered oldest first. Run `python run.py predict` with the pinned dependencies. Keep raw inputs out of Git. The script uses the latest 504 known outcomes and leaves the last forecast unscored.

## Market watch

Choose **Market watch** above the experiments. The [TradingView](https://www.tradingview.com/) chart covers the seven research tickers. Quotes can be delayed. The embedded chart loads in the browser and sends no prices to the Python strategy.

The separate currency panel checks [Bank of Canada daily rates](https://www.bankofcanada.ca/rates/exchange/daily-exchange-rates/) every five minutes while open. It uses up to 120 observations per pair. A simulated long position requires the trailing 20-observation mean to exceed the 50-observation mean. Otherwise the rule stays flat. A missing feed, failed validation or observation older than four calendar days pauses the signal. No orders are submitted. No background job or API key is needed. Historical reports stay fixed.

## Explore the evidence

Start with **Portfolios** to compare three allocations against SPY. Set a hypothetical USD balance and switch between monthly equity and the deepest daily drawdown in each month. The first and last months are partial. The chart uses [monthly summaries](reports/phase9_results/monthly.csv) derived from the simulation. The full-period statistics use daily returns.

In **Boosting**, select a model to compare its probability error, accuracy and net return against the historical up-day rate.

Use Python 3.13. From the project root on macOS run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

In PyCharm, select the project interpreter and run **app.py**. The public version opens seven research comparisons using the included summary tables. The full local edition also includes portfolio, market, allocation, model, risk and simulated trading views.

1. Choose **Trading rules** and compare gross and net results. The five-session rule beat buy-and-hold in only the middle of three evaluation blocks.
2. Switch to **Seven assets**. Inspect the return gap against each asset’s own benchmark.
3. Open **Boosting**. Compare Brier scores against the historical frequency of positive days. Lower is better.
4. In **Pairs**, compare the screened strategy and the illustrative trade, then inspect each block’s adjusted p-values.

## What the experiments found

| Question | Observed result | Evidence |
|---|---|---|
| Did any boosted model improve the probability baseline? | All eight had higher mean squared probability error than the historical up rate. | [Forecast scores](reports/boosting/metrics.csv) |
| Did volatility timing help? | Each of three dynamic rules trailed its retrospective exposure-matched control in return. | [Regime tests](reports/regimes/metrics.csv) |
| Which allocation limited drawdown? | Minimum variance fell 8.93% from peak to trough versus 18.76% for SPY. | [Risk metrics](reports/phase9_results/metrics.csv) |
| Which pairs qualified? | None of 63 pair-window tests passed the corrected screen. The strategy held cash. | [Screen](reports/pairs/screen.csv) |

The common evaluation window covers 753 close-to-close intervals from December 11, 2023 through December 11, 2026. It was reused during development. Results are exploratory. The paper ledger is separate, and this software cannot place brokerage orders.

## Project map

| Location | Purpose |
|---|---|
| [app.py](app.py) and [summary.py](summary.py) | Streamlit, Plotly and the explicit summary export list |
| [research](research) | Baselines, feature engineering, forecasting, portfolio construction, regimes and pairs |
| [tests](tests) | Date alignment, information leakage, costs, risk constraints, app controls and ledger safety |
| [run.py](run.py) | Rebuild and test commands |
| [paper.py](paper.py), [daily.py](daily.py), [schedule_mac.py](schedule_mac.py) | Local virtual ledger and optional macOS job |
| [Methods](docs/methods.md) | Mathematical definitions, assumptions and model limitations |
| [Reproduction](docs/reproduction.md) | Inputs, PyCharm instructions, verification and publication boundaries |

Run `python run.py smoke` to test the public edition. The full edition also supports `python run.py verify`, `python run.py build` and `python run.py test`. No API keys are required.
