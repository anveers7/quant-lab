import unittest

import numpy as np
import pandas as pd
import phase15 as m


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = m.prices()
        cls.t, cls.d, cls.l, cls.metrics = m.run(cls.p)

    def test_dates(self):
        self.assertEqual(len(self.d), 753)
        for k, g in self.t.groupby("Block"):
            self.assertEqual(len(g), 21)
            self.assertLess(g["Training end"].max(), self.d[self.d.Block == k].Signal.min())
        self.assertTrue((self.l.Signal < self.l.Entry).all())
        self.assertTrue((self.l.Entry < self.l.Exit).all())

    def test_cash(self):
        self.assertFalse(self.t.Eligible.any())
        self.assertTrue((self.d["Screened equity"] == 10000).all())

    def test_accounting(self):
        pnl = self.d["Gross PnL"].sum() - self.d.Fees.sum() - self.d.Borrow.sum()
        self.assertAlmostEqual(pnl, self.l.PnL.sum())
        self.assertAlmostEqual(pnl, self.d.Equity.iloc[-1] - 10000)
        self.assertAlmostEqual(self.d.Fees.sum(), self.l.EntryFee.sum() + self.l.ExitFee.sum())
        self.assertAlmostEqual(self.d.Borrow.sum(), self.l.Borrow.sum())
        self.assertTrue((self.l.A_USD * self.l.B_USD < 0).all())

    def test_future(self):
        changed = self.p.copy()
        changed.iloc[-150:, 3] *= np.linspace(1.01, 1.2, 150)
        t, d, _, _ = m.run(changed)
        pd.testing.assert_frame_equal(self.t, t)
        pd.testing.assert_frame_equal(self.d.iloc[:-150], d.iloc[:-150])
