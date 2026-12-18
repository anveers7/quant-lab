# Design and limitations

## From closing prices to predictions

The first 70% of 2,514 observations initialize training. The remainder gives 753 holding intervals. The decision at close $t$ may first trade at close $t+1$. The label is

$$y_t = \mathbf{1}\{P_{t+2}/P_{t+1}-1 > 0\}.$$

Training excludes the two immediately preceding signal rows at each boundary so every target is realized before the next evaluation block. For a binary position $w_t$, wealth grows by

$$ (1-0.0005 |w_t-w_{t-1}|)(1+w_t r_{t+2}). $$

A single buy remains open at the end of a buy-and-hold backtest. The pairs experiment explicitly exits both legs at each block boundary. These details matter when comparing turnover.

## Forecast quality and model selection

Phases 1–3 establish a simulated baseline, acquire historical closes and visualize returns. Phases 4–5 compare logistic regression, classification trees and random forests using 15 lagged price, trend and volatility features. AUC measures ranking. The Brier score averages squared probability errors. The bootstrap resamples 20-session blocks of paired net returns and does not refit the models.

Phases 6–7 test holding periods and probability bands. Walk-forward tuning compares 72 combinations on three earlier 126-session validation segments. The fixed five-day experiment is separate from the parameter choices made by the tuner. A shared time period, a small selected universe and correlated holdings limit generalization.

Phase 13 fits boosted trees with all features or the seven highest training-only ANOVA scores. Logistic calibration uses 378 earlier out-of-sample predictions. Phase 14 fits K-means, Gaussian mixtures and a forward-filtered hidden Markov model. Low, medium and high volatility map to 100%, 65% and 30% invested. Fixed controls matched to realized exposure are hindsight diagnostics.

## Portfolio optimization and risk

Phase 8 uses 756 returns ending before the rebalance date. For annualized sample mean $\mu$ and covariance $\Sigma$, the long-only optimizer solves either

$$\min_w w^\top\Sigma w \quad\text{or}\quad \max_w \frac{w^\top\mu}{\sqrt{w^\top\Sigma w}}, \qquad w_i\geq0,\ \sum_i w_i=1.$$

Targets reset every 63 sessions. Between trades, holdings drift. Fees apply to purchases and sales. CAGR uses 252 sessions per year, and cash and risk-free rates are zero. Peak-to-trough drawdown includes initial capital. The trailing CVaR estimate averages observed losses at or above the selected historical loss percentile.

Phase 9 adds risk parity, fractional Kelly, volatility targeting and stress tests. A 30% target cap can be exceeded by subsequent market drift. The 10,000 one-year resamples use 21-session circular blocks of historical net returns. They cannot include unobserved regimes. Costs, liquidity and financing assumptions can materially change the results.

## Pairs and paper trading

Phase 15 regresses log prices over 756 earlier observations. It applies a Holm correction across 21 Engle–Granger tests and a threshold of 0.05/3 across the three windows. It assumes integrated inputs. A 63-session rolling z-score uses prior residuals. Positions enter from two to four standard deviations and exit on convergence, a stop, 40 sessions or block end. The simulation assumes 2% annual short borrow, available inventory and no margin calls. The example deliberately bypasses the significance screen.

Phases 10–12 provide an interactive dashboard and optional paper simulation. The forward simulator retains its original minimum-variance policy with a 5% cash reserve, 30% target cap and next-close exit after a 10% drawdown. Gaps can cause larger losses. Later experiments never change the paper policy.
