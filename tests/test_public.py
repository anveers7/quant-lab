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
