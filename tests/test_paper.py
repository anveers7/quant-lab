import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import paper as m


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = pd.read_csv(m.ROOT / "data/replay.csv", index_col=0, parse_dates=[0])

    def test_execution(self):
        s = m.replay(10000, 0)
        self.assertFalse(s["orders"])
        self.assertAlmostEqual(sum(s["pending"]), 0.95)
        self.assertLessEqual(max(s["pending"]), 0.3)
        one = m.replay(10000, 1)
        self.assertAlmostEqual(one["daily"][-1]["Equity"], 10000 / (1 + 0.95 * m.FEE))
        self.assertAlmostEqual(sum(t["Fee"] for t in one["orders"]), one["daily"][-1]["Fees"])

    def test_idempotent_and_catchup(self):
        with tempfile.TemporaryDirectory() as d:
            db = m.Path(d) / "test.db"
            m.account(self.p.iloc[:-100], 10000, db)
            for i in [80, 36, 12, 0]:
                s = m.account(self.p.iloc[: len(self.p) - i], path=db)
            self.assertEqual(s, m.account(self.p, path=db))
            self.assertEqual(s, m.replay())
            self.assertAlmostEqual(sum(s["values"]) + s["cash"], s["daily"][-1]["Equity"])
            self.assertTrue(all(t["Signal"] < t["Fill"] for t in s["orders"]))

    def test_halt(self):
        p = self.p.copy()
        p.iloc[-3:] *= 0.6
        s = m.initialize(p.iloc[:-5], 10000)
        m.advance(s, p)
        self.assertTrue(s["halted"])
        self.assertEqual(sum(s["values"]), 0)
        self.assertEqual(s["cash"], s["daily"][-1]["Equity"])

    def test_ui(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(m, "account", wraps=m.account) as ledger,
        ):
            original = ledger._mock_wraps
            ledger.side_effect = lambda p=None, capital=None: original(
                p, capital, m.Path(d) / "temp.db"
            )
            import daily
            import schedule_mac

            with (
                patch.object(m, "download", return_value=self.p.iloc[:-1]),
                patch.object(daily, "update", side_effect=lambda: original_update()),
                patch.object(schedule_mac, "active", return_value=False),
            ):

                def original_update():
                    original(self.p, path=m.Path(d) / "temp.db")
                    return dict(Status="Updated", Summary="OK")

                a = AppTest.from_file(str(m.ROOT / "app.py"), default_timeout=90).run()
                self.assertFalse(a.exception)
                a.sidebar.radio[0].set_value("Paper trading").run()
                a.main.radio[0].set_value("Forward paper account").run()
                a.button[0].click().run()
                self.assertEqual(a.metric[0].value, "$10,000.00")
                a.button[0].click().run()
                self.assertFalse(a.exception)
                self.assertEqual(a.metric[0].value, "$9,995.25")
