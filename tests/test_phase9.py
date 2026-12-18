import unittest

import numpy as np
import phase9 as m


class RiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = m.base.prices()
        cls.r, cls.w, cls.end = m.backtest(cls.p)

    def test_phase8(self):
        self.assertEqual(len(self.r), 753)
        np.testing.assert_allclose(self.r.iloc[:, :4], m.base.simulate(self.p)[0], atol=1e-12)
        np.testing.assert_allclose(
            self.r["Capped Sharpe"],
            m.base.simulate(self.p, cap=0.3)[0]["Maximum Sharpe"],
            atol=1e-12,
        )

    def test_parity(self):
        for _, row in self.w[self.w.Strategy == "Risk parity"].iterrows():
            w = row[m.base.ASSETS].to_numpy(float)
            cov = m.base.estimates(self.p, self.p.index.get_loc(row.Entry))[1]
            np.testing.assert_allclose(w * (cov @ w) / (w @ cov @ w), 1 / 7, atol=1e-5)

    def test_caps(self):
        self.assertTrue(self.w.Cash.min() >= -1e-10)
        self.assertTrue(self.w[self.w.Strategy == "Half Kelly"].Cash.min() >= 0.5 - 1e-10)
        self.assertTrue((self.w.Signal < self.w.Entry).all())

    def test_tail(self):
        for level in (0.95, 0.99):
            var, cvar = m.tail(self.r, level)
            self.assertTrue((cvar >= var).all())
            np.testing.assert_allclose(
                cvar,
                -np.sort(self.r.values, axis=0)[: int(np.ceil(len(self.r) * (1 - level)))].mean(
                    axis=0
                ),
            )

    def test_past_only(self):
        i = self.p.index.get_loc("2023-12-11")
        changed = self.p.copy()
        changed.iloc[i:] *= 1.7
        np.testing.assert_allclose(m.targets(self.p, i), m.targets(changed, i))
