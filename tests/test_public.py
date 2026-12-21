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


class DirectionTests(unittest.TestCase):
    def test_dates_and_labels(self):
        import direction

        series = pd.Series(
            range(1, 101), index=pd.bdate_range("2024-01-01", periods=100), dtype=float
        )
        x, y = direction.features(series)
        series.iloc[-1] = 1
        changed, labels = direction.features(series)
        pd.testing.assert_frame_equal(x.iloc[:-1], changed.iloc[:-1])
        self.assertTrue(pd.isna(labels.iloc[-1]))
        self.assertEqual((y.iloc[-2], labels.iloc[-2]), (1, 0))
        with self.assertRaises(ValueError):
            direction.features(series[::-1])

    def test_rolling_fit(self):
        import direction
        import numpy as np

        series = pd.Series(
            100 + np.sin(np.arange(340)), index=pd.bdate_range("2022-01-01", periods=340)
        )
        x, y = direction.features(series)
        ref = direction.predict(x, y, 260, 270)
        y.iloc[260:] = 0
        pd.testing.assert_frame_equal(ref, direction.predict(x, y, 260, 270))
        self.assertAlmostEqual(ref[direction.BASE].iloc[0], y.iloc[:260].mean())

    def test_score_table(self):
        import direction

        import predictions

        scores = pd.read_csv(predictions.PATH)
        self.assertEqual(set(scores.Ticker), set(direction.TICKERS))
        self.assertEqual(len(scores), 28)
        for _, rows in scores.groupby("Ticker"):
            self.assertEqual(set(rows.Model), set(direction.MODELS + [direction.BASE]))
        self.assertTrue(scores.Up.between(0, 1).all())
        self.assertTrue((scores.Sessions == 504).all())
        self.assertTrue(
            (scores.filter(regex="^Block").mean(axis=1) - scores.Accuracy).abs().max() < 1e-8
        )
        self.assertEqual(predictions.stance(0.55, 55), "Long")
        self.assertEqual(predictions.stance(0.549, 55), "Flat")

    def test_predictions_page(self):
        a = AppTest.from_string("from predictions import show; show()", default_timeout=30).run()
        self.assertFalse(a.exception)
        a.selectbox[0].set_value("Random forest").run()
        a.slider[0].set_value(65).run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.dataframe[0].value), 4)
        self.assertEqual(
            a.metric[3].value,
            "Long"
            if a.dataframe[0].value.loc["Random forest", "Snapshot P(up)"] >= 0.65
            else "Flat",
        )


class ForwardTests(unittest.TestCase):
    def test_record_and_settle(self):
        import forward as f
        from forward_view import metrics

        cal = f.calendar()
        rows = cal.sessions_in_range("2022-01-03", "2026-12-21")
        prices = pd.DataFrame(100.0, index=rows, columns=f.TICKERS)
        prices.loc["2026-12-18", "SPY"] = 102

        def probs(s):
            return dict.fromkeys(f.NAMES, 0.6)

        before = pd.Timestamp("2026-12-18T06:30Z")
        data = prices.iloc[:-2]
        issue = f.update(pd.DataFrame(columns=f.FIELDS), data, before, cal, probs)
        self.assertEqual(len(issue), 7)
        self.assertTrue(issue.Actual.isna().all())
        self.assertTrue(metrics(issue).empty)
        again = f.update(issue, data, before, cal, lambda s: self.fail("Reissued"))
        pd.testing.assert_frame_equal(again, issue)
        settled = f.update(issue, prices.iloc[:-1], pd.Timestamp("2026-12-18T23:23Z"), cal, probs)
        self.assertEqual(len(settled), 14)
        self.assertEqual(settled.Target.iloc[-1], "2026-12-21")
        self.assertAlmostEqual(metrics(settled).Accuracy.iloc[0], 1 / 7)
        self.assertAlmostEqual(metrics(settled).Brier.iloc[0], (0.4**2 + 6 * 0.6**2) / 7)
        late = f.update(issue, prices, pd.Timestamp("2026-12-21T23:23Z"), cal, probs)
        self.assertNotIn("2026-12-21", late.Target.tolist())
        self.assertEqual(late.Actual.iloc[0], 1)
        with self.assertRaises(ValueError):
            f.update(issue, data.iloc[:-1], before, cal, probs)
        no_backfill = f.update(issue.iloc[:0], data, pd.Timestamp("2026-12-18T15:00Z"), cal, probs)
        self.assertTrue(no_backfill.empty)

    def test_ledger(self):
        import forward as f

        cal = f.calendar()
        d = pd.read_csv(f.FILE)
        self.assertFalse(d.duplicated(["Ticker", "Target"]).any())
        for target, group in d.groupby("Target"):
            self.assertEqual(set(group.Ticker), set(f.TICKERS))
            self.assertTrue(
                (pd.to_datetime(group.IssuedUTC, utc=True) < cal.session_open(target)).all()
            )
            self.assertTrue((group.AsOf == str(cal.previous_session(target).date())).all())
            self.assertTrue(group[f.NAMES].apply(lambda col: col.between(0, 1)).all().all())
        a = AppTest.from_string("from forward_view import show; show()", default_timeout=30).run()
        self.assertFalse(a.exception)
        a.selectbox[0].set_value("AAPL").run()
        self.assertFalse(a.exception)
        self.assertEqual(int(a.metric[1].value) + int(a.metric[2].value), d.Target.nunique())
