import unittest

from phase7 import ROOT, TICKERS, evaluate, load, np, pd


class CrossAsset(unittest.TestCase):
    def test_all_assets(self):
        dates = pd.DatetimeIndex(pd.read_csv(ROOT / "indicators.csv", parse_dates=[0]).Date)
        for ticker in TICKERS:
            with self.subTest(ticker=ticker):
                p = load(ticker, dates, ROOT)
                df, rows = evaluate(p)
                self.assertEqual(len(df), 753)
                self.assertAlmostEqual(rows[0][4], 0.9995 * p.iloc[-1] / p.loc["2023-12-11"] - 1)
                np.testing.assert_allclose(df.Return, p.pct_change().loc[df.End])
                pos = df["Five sessions position"].to_numpy()
                buys = np.flatnonzero(np.diff(pos, prepend=0) == 1)
                for i in buys:
                    self.assertTrue(pos[i : i + 5].all())
                for row in rows:
                    self.assertAlmostEqual(np.prod(1 + np.array(row[-3:])), 1 + row[4])
