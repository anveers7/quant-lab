import unittest

import pandas as pd
import phase6
from streamlit.testing.v1 import AppTest

import summary


class PublicTests(unittest.TestCase):
    def test_navigation(self):
        app = AppTest.from_file(str(summary.ROOT / "app.py"), default_timeout=90).run()
        self.assertFalse(app.exception)
        for topic in summary.FILES:
            with self.subTest(page=topic):
                app.main.selectbox[0].set_value(topic).run()
                self.assertFalse(app.exception)
                self.assertGreater(len(app.dataframe[0].value), 0)

    def test_rules(self):
        pos, _ = phase6.positions([0.9, 0.2, 0.2, 0.2, 0.2, 0.2], 0, 5)
        self.assertEqual(pos.tolist(), [1, 1, 1, 1, 1, 0])

    def test_screen(self):
        t = pd.read_csv(summary.ROOT / "reports/pairs/screen.csv")
        self.assertEqual(len(t), 63)
        self.assertTrue((t.Eligible == ((t["Holm p"] < 0.05 / 3) & (t.Beta > 0))).all())


class DashboardTests(unittest.TestCase):
    def test_monthly_matches_daily_metrics(self):
        import performance as perf

        table = pd.read_csv(perf.PATH)
        scores = pd.read_csv(perf.PATH.with_name("metrics.csv"), index_col=0)
        self.assertEqual(set(table.Strategy), set(perf.STRATEGIES))
        for name, group in table.groupby("Strategy"):
            self.assertEqual(group.Through.nunique(), 37)
            self.assertAlmostEqual(group.Growth.iloc[-1] - 1, scores.at[name, "Net"])
            self.assertAlmostEqual(group["Worst drawdown"].min(), scores.at[name, "Drawdown"])

    def test_peak_carries_across_months(self):
        import performance as perf

        days = pd.to_datetime(["2024-01-31", "2024-02-01", "2024-02-02"])
        returns = pd.DataFrame({k: [-0.1, -0.1, 0.2] for k in perf.STRATEGIES}, index=days)
        self.assertAlmostEqual(perf.summarize(returns).iloc[-1]["Worst drawdown"], -0.19)

    def test_selections(self):
        app = AppTest.from_file(str(summary.ROOT / "app.py"), default_timeout=90).run()
        app.main.selectbox[1].set_value("Equal weight")
        app.number_input[0].set_value(20000)
        app.main.radio[0].set_value("Drawdown").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "$34,896")
        app.main.selectbox[0].set_value("Boosting").run()
        app.main.selectbox[1].set_value("Decision tree").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "0.2528")


class MarketTests(unittest.TestCase):
    @staticmethod
    def sample():
        dates = pd.bdate_range("2026-01-05", periods=85)
        rows = [
            {"d": str(d.date()), "FXUSDCAD": {"v": str(1 + i / 1000)}} for i, d in enumerate(dates)
        ]
        return dates, rows

    def test_signal_and_staleness(self):
        from market_watch import indicators, signal

        dates, rows = self.sample()
        today = dates[-1].date()
        df = indicators(rows[::-1], "FXUSDCAD", today)
        self.assertAlmostEqual(df.MA20.iloc[-1], 1.0745)
        self.assertEqual(signal(df, today), ("Long", None))
        self.assertEqual(signal(df, today + pd.Timedelta(days=5)), ("Paused", None))
        for row in rows[-18:]:
            row["FXUSDCAD"]["v"] = "0.8"
        state, change = signal(indicators(rows, "FXUSDCAD", today), today)
        self.assertEqual(state, "Flat")
        self.assertTrue(dates[-18].date() <= change <= today)

    def test_invalid_data(self):
        from market_watch import indicators

        dates, rows = self.sample()
        for bad in [
            rows[:50],
            rows + [rows[-1]],
            rows[:15] + rows[30:],
            rows[:-1] + [dict(rows[-1], FXUSDCAD={"v": "nan"})],
        ]:
            with self.assertRaises(ValueError):
                indicators(bad, "FXUSDCAD", dates[-1].date())
        with self.assertRaises(ValueError):
            indicators(rows, "FXUSDCAD", dates[-2].date())

    def test_outage(self):
        from unittest.mock import patch

        import requests

        with patch("market_watch.fetch", side_effect=requests.Timeout()):
            a = AppTest.from_string("from market_watch import show; show()").run()
            self.assertFalse(a.exception)
            self.assertIn("Signal paused", a.warning[0].value)
            self.assertFalse(a.metric)
