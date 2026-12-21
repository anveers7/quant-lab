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


class SimulationTests(unittest.TestCase):
    def setUp(self):
        import forward
        import simulation as sim

        self.cal = forward.calendar()
        self.day = pd.Timestamp("2026-12-21")
        self.now = pd.Timestamp("2026-12-21T08:00Z")
        self.prior = self.cal.previous_session(self.day)
        self.after = pd.Timestamp("2026-12-21T23:23Z")
        self.batch = pd.DataFrame(
            [
                dict(
                    Ticker=t,
                    AsOf="2026-12-18",
                    Target="2026-12-21",
                    IssuedUTC="2026-12-21T07:00Z",
                    Actual=None,
                    **dict.fromkeys(sim.MODELS, 0.55 if t == "AAPL" else 0.5),
                )
                for t in sim.TICKERS
            ]
        )
        self.bars = {
            t: pd.DataFrame({"open": [100.0], "close": [110.0]}, index=[self.day])
            for t in sim.TICKERS
        }
        self.plan = sim.advance(sim.initial(), self.batch, {}, self.prior, self.now, self.cal)

    def test_costs_retries_and_timing(self):
        import simulation as sim

        self.assertEqual(self.plan["pending"]["orders"], {"AAPL": 2000})
        self.assertEqual(
            sim.advance(self.plan, self.batch, {}, self.prior, self.now, self.cal), self.plan
        )
        done = sim.advance(self.plan, self.batch, self.bars, self.day, self.after, self.cal)
        self.assertEqual(done["capital"], 10197.90)
        self.assertEqual(done["sessions"][0]["fees"], 2.10)
        self.assertEqual(
            sim.advance(done, self.batch, self.bars, self.day, self.after, self.cal), done
        )
        self.assertIsNone(
            sim.advance(
                sim.initial(), self.batch, {}, self.prior, self.cal.session_open(self.day), self.cal
            )["pending"]
        )
        self.bars["AAPL"].iloc[0, 0] = 0
        with self.assertRaises(ValueError):
            sim.advance(self.plan, self.batch, self.bars, self.day, self.after, self.cal)
        self.assertEqual(self.plan["capital"], 10000)

    def test_stop_and_caps(self):
        import simulation as sim

        self.batch[sim.MODELS] = 0.6
        state = sim.advance(sim.initial(), self.batch, {}, self.prior, self.now, self.cal)
        self.assertLessEqual(sum(state["pending"]["orders"].values()), 8000)
        for bar in self.bars.values():
            bar.iloc[0, 1] = 80
        done = sim.advance(state, self.batch, self.bars, self.day, self.after, self.cal)
        self.assertTrue(done["halted"])
        self.assertFalse(sim.plan(self.batch, done["capital"], True, self.now, self.cal)["orders"])
        self.batch[sim.MODELS] = 0.4
        flat = sim.advance(sim.initial(), self.batch, {}, self.prior, self.now, self.cal)
        self.assertEqual(
            sim.advance(flat, self.batch, {}, self.day, self.after, self.cal)["capital"], 10000
        )

    def test_public_ledger(self):
        import json

        import simulation as sim

        state = json.loads(sim.FILE.read_text())
        days = state["sessions"] + ([state["pending"]] if state["pending"] else [])
        dates = [row["target"] for row in days]
        self.assertEqual(dates, sorted(set(dates)))
        balance = sim.START
        for row in days:
            self.assertLess(pd.Timestamp(row["created"]), self.cal.session_open(row["target"]))
            self.assertLessEqual(sum(row["orders"].values()), balance * sim.GROSS + 0.001)
            if "net" in row:
                balance = round(balance + row["net"], 2)
                self.assertEqual(balance, row["end"])
        self.assertEqual(balance, state["capital"])

    def test_settled_dashboard(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import simulation as sim

        result = sim.advance(self.plan, self.batch, self.bars, self.day, self.after, self.cal)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "test.json"
            ledger.write_text(json.dumps(result))
            with patch("paper_view.FILE", ledger):
                a = AppTest.from_string(
                    "from paper_view import show; show()", default_timeout=30
                ).run()
                self.assertFalse(a.exception)
                self.assertEqual(a.metric[0].value, "$10,197.90")
                self.assertEqual(len(a.dataframe), 2)


class RiskTests(unittest.TestCase):
    def test_position_caps(self):
        from risk_study import weights

        hist = pd.DataFrame({t: [-0.04, 0.04] * 30 for t in ("a", "b", "c")})
        scores = pd.Series({"a": 0.55, "b": 0.6, "c": 0.54})
        self.assertEqual(weights(scores, hist, "Equal sizing"), {"a": 0.2, "b": 0.2})
        self.assertAlmostEqual(sum(weights(scores, hist, "Correlation cap").values()), 0.30)
        self.assertLess(weights(scores, hist, "Both caps")["a"], 0.1)
        self.assertEqual(weights(scores * 0, hist, "Volatility cap"), {})

    def test_stop_and_fees(self):
        from risk_study import fill

        bar = pd.Series(dict(open=100, low=98, close=110))
        self.assertEqual(fill(1000, bar, 2), (-21.99, 0.99, 1))
        self.assertEqual(fill(1000, bar, 3), (98.95, 1.05, 0))

    def test_halt_keeps_cash(self):
        from risk_study import simulate

        days = pd.bdate_range("2025-01-31", periods=2)
        bars = {
            "a": pd.DataFrame(
                {"open": [100, 100], "low": [40, 100], "close": [40, 150]}, index=days
            )
        }
        result = simulate(days, [{"a": 0.2}] * 2, bars, 0)
        self.assertEqual(result["Trades"], 1)
        self.assertEqual(result["Halted"], "2025-01-31")
        self.assertEqual(result["Equity"][0], result["Equity"][1])

    def test_risk_dashboard(self):
        import json

        from risk_view import REPORT

        data = json.loads(REPORT.read_text())
        self.assertEqual(len({(s["Rule"], s["Stop"]) for s in data["Results"]}), 16)
        for s in data["Results"]:
            self.assertAlmostEqual(min(s["Worst"]), s["Drawdown"], places=7)
            self.assertEqual(s["End"], s["Equity"][-1])
            self.assertLessEqual(s["Exposure"], 0.8)
        a = AppTest.from_file(str(summary.ROOT / "app.py"), default_timeout=40).run()
        a.main.segmented_control[0].set_value("Risk lab").run()
        self.assertFalse(a.exception)
        a.main.selectbox[0].set_value("Equal sizing")
        a.main.radio[0].set_value("Off")
        a.main.radio[1].set_value("Drawdown").run()
        self.assertFalse(a.exception)
        self.assertEqual(a.metric[0].value, f"${data['Results'][0]['End']:,.2f}")
        self.assertEqual(len(a.dataframe[0].value), 16)


class StudyTests(unittest.TestCase):
    def test_trailing_features(self):
        import numpy as np

        from model_study import inputs

        t = np.arange(450)
        close = pd.Series(
            100 + np.sin(t / 5) + t * 0.02, index=pd.bdate_range("2021-01-04", periods=len(t))
        )
        x, y = inputs(close, close)
        changed = close.copy()
        changed.iloc[-50:] *= 1.4
        altered, _ = inputs(changed, changed)
        pd.testing.assert_frame_equal(x.iloc[:-50], altered.iloc[:-50])
        self.assertTrue(pd.isna(y.iloc[-1]))
        self.assertTrue(x["RSI 14"].between(0, 100).all())

    def test_validation_isolation(self):
        import numpy as np

        from model_study import fold

        rng = np.random.default_rng(2)
        x = rng.normal(size=(700, 10))
        y = rng.integers(0, 2, 700)
        scores, a, _ = fold(x, y, 600)
        y[600:] = 1 - y[600:]
        after, b, _ = fold(x, y, 600)
        self.assertEqual(a, b)
        for key in scores:
            np.testing.assert_allclose(scores[key], after[key])
        y[474:600] = 1 - y[474:600]
        self.assertEqual(fold(x, y, 600)[1], a)

    def test_reconcile_replay(self):
        import json

        import risk_study
        import study_view

        report = json.loads(study_view.REPORT.read_text())
        portfolio = report["portfolios"][study_view.REF]
        ref = json.loads(risk_study.REPORT.read_text())["Results"][0]
        self.assertAlmostEqual(portfolio["Net USD"], ref["End"] - 10000, places=2)
        self.assertEqual(portfolio["Fees USD"], ref["Fees"])
        self.assertEqual(portfolio["Trades"], ref["Trades"])
        for entry in report["assets"].values():
            self.assertEqual(len(entry["blocks"]), 8)
            totals = entry["scores"]["All sessions"]
            for key in totals:
                n = sum(
                    vals[key]["Count"]
                    for label, vals in entry["scores"].items()
                    if label != "All sessions"
                )
                self.assertEqual(n, totals[key]["Count"])

    def test_study_views(self):
        a = AppTest.from_file(str(summary.ROOT / "app.py"), default_timeout=40).run()
        a.main.segmented_control[0].set_value("Model study").run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.dataframe[0].value), 7)
        a.main.selectbox[0].set_value("AAPL").run()
        a.main.selectbox[1].set_value(a.main.selectbox[1].options[1]).run()
        self.assertFalse(a.exception)
        a.main.radio[0].set_value("Feature importance").run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.dataframe[0].value), 10)
        a.main.radio[0].set_value("Trading costs").run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.metric), 3)


class TradeStudyTests(unittest.TestCase):
    def test_filter_timing(self):
        import numpy as np

        from strategy_study import WARM, eligible, expected_net

        scores = np.full((WARM + 10, 1), 0.57)
        prices = np.full_like(scores, 100.0)
        closes = prices.copy()
        closes[WARM:] = 150
        edge = expected_net(scores, closes, prices, 5)
        self.assertAlmostEqual(edge[0, 0], -0.001)
        self.assertGreater(edge[1, 0], 0)
        probs = np.array([[[0.49, 0.61, 0.61]]])
        self.assertTrue(eligible(probs, 55, False, -1, edge[:1]).item())
        self.assertFalse(eligible(probs, 55, True, -1, edge[:1]).item())
        self.assertFalse(eligible(probs, 55, False, 0, edge[:1]).item())
        scores[WARM:] = 0.8
        self.assertTrue(np.isnan(expected_net(scores, closes, prices, 5)[0, 0]))

    def test_nonoverlapping_baskets_and_exit(self):
        import numpy as np

        from strategy_study import replay

        dates = pd.bdate_range("2025-01-06", periods=5)
        opens = np.full((5, 1), 100.0)
        closes = opens.copy()
        closes[2] = 110
        ok = np.ones_like(opens, dtype=bool)
        result = replay(dates, ok, closes, opens, closes / opens, 3)
        self.assertEqual(result["Trades"], 1)
        self.assertEqual(result["Fees"], 2.10)
        self.assertAlmostEqual(result["Net"], 0.01979)
        closes[0] = 40
        opens[1] = 35
        result = replay(dates, ok, closes, opens, closes / opens, 3)
        self.assertEqual(result["Halt"], "2025-01-06")
        self.assertEqual(result["Trades"], 1)
        self.assertAlmostEqual(result["Gross"], -1300.0)

    def test_selection_and_baseline(self):
        import json

        import risk_study
        from strategy_study import REPORT, select_rule

        data = pd.read_csv(REPORT)
        self.assertEqual(len(data), 162)
        first = data[data.Window == "Selection"]
        self.assertEqual(data[data.Selected].ID.tolist(), [select_rule(first)] * 3)
        self.assertLess(first.End.max(), data[data.Window == "Evaluation"].Start.min())
        base = data[(data.Window == "Full") & (data.ID == 0)].iloc[0]
        ref = json.loads(risk_study.REPORT.read_text())["Results"][0]
        for field in ["Trades", "Fees", "Net", "Drawdown"]:
            self.assertAlmostEqual(base[field], ref[field])
        self.assertLess((data.Net * 10000 - data.Gross + data.Fees).abs().max(), 0.0001)

    def test_interactive_trade_study(self):
        a = AppTest.from_file(str(summary.ROOT / "app.py"), default_timeout=40).run()
        a.main.segmented_control[0].set_value("Trade study").run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.metric), 4)
        a.toggle[0].set_value(True).run()
        a.selectbox[1].set_value(1)
        a.selectbox[2].set_value("No").run()
        self.assertFalse(a.exception)
        self.assertEqual(a.dataframe[0].value.Net.nunique(), 1)
        a.selectbox[3].set_value("10 bp")
        a.main.radio[0].set_value("Full").run()
        self.assertFalse(a.exception)
