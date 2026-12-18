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
