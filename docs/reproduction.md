# Reproducing the study

## Local edition

Open the extracted QuantLab folder in PyCharm. Choose the Python 3.13 interpreter used for the earlier phases or create a fresh virtual environment. In PyCharm's terminal at the project root run the following with that interpreter.

```bash
python3 -m pip install -r requirements.txt
python3 run.py verify
python3 app.py
```

The dashboard opens on Research. Open Trading rules and select Orders to inspect the change in turnover. Other pages are available when the local data is present. Stop the server using Ctrl+C before rebuilding.

```bash
python3 run.py build
python3 run.py test
```

Build runs the offline stages in sequence and refreshes local outputs and aggregate reports. The paper scheduler is never launched by build or test. The original phases stay in their own folders. The tests exercise temporary ledger files and mock notification and scheduler calls. The app retains Phase 12's existing macOS account location under ~/Library/Application Support/QuantLab12. Choosing the forward account and updating it affects that shared account. To avoid changes, use replay. The optional LaunchAgent requires a signed-in Mac and uses Mac local time.

## Source edition

The source ZIP contains the code, aggregate tables, README figure and automated checks. Run python3 app.py to use the Research page or python3 run.py smoke for the three public checks. Use the README setup instructions first. The optional macOS scheduler is only relevant to the local edition. The public app uses a loopback address by default. Keep any instance with local account controls private.

To reproduce all outputs, copy the following inputs from the local edition into data/ at the project root. These local inputs are excluded from Git.

| Input | Source and format |
|---|---|
| SP500.csv | Original [FRED SP500](https://fred.stlouisfed.org/series/SP500) daily price index, observation_date and SP500 |
| phase7_prices/{ticker}.csv | Seven individual [Yahoo Finance](https://finance.yahoo.com/) adjusted-close CSVs with Date and Adj Close for SPY, QQQ, AAPL, MSFT, NVDA, GLD and TLT |
| replay.csv | Independent Phase 11 paper replay with Date and the seven adjusted price columns in that same order |

The research inputs run December 12, 2016 through December 11, 2026. The replay ends December 16, 2026. The replay needs at least 857 aligned closes and is used by the paper tests. Input checksums in inputs.json identify the exact snapshots. Provider revisions or software differences can change outcomes, especially decision-tree splits. Use data you have permission to access. A fresh provider download may no longer reproduce these historical files.

## Publication

Use the separate source ZIP for GitHub. Extract it and keep the hidden .github and .gitignore entries. Initialize Git in the extracted folder if needed. Review the staged file list before publishing. Do not upload the full personal archive, market-data files, SQLite files, settings, account logs or credentials. The workflow runs public tests on push or pull request. No repository URL, credentials, license or public visibility has been assumed.
