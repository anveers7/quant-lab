import unittest

import numpy as np
import phase8 as m


class PortfolioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = m.prices()
        cls.r, cls.weights = m.simulate(cls.p)

    def test_benchmark(self):
        self.assertEqual(len(self.r), 753)
        expected = self.p.SPY.iloc[-1] / self.p.SPY.loc["2023-12-11"] / (1 + m.COST)
        self.assertAlmostEqual((1 + self.r["SPY only"]).prod(), expected)

    def test_weights(self):
        w = self.weights[m.ASSETS].values
        np.testing.assert_allclose(w.sum(axis=1), 1)
        self.assertTrue((w >= 0).all())
        self.assertTrue((self.weights.Signal < self.weights.Entry).all())
        _, c = m.simulate(self.p, cap=0.30)
        self.assertLessEqual(c.loc[c.Strategy == "Maximum Sharpe", m.ASSETS].max().max(), 0.3000001)

    def test_no_lookahead(self):
        i = self.p.index.get_loc("2023-12-11")
        changed = self.p.copy()
        changed.iloc[i:] *= 2
        for a, b in zip(m.estimates(self.p, i), m.estimates(changed, i)):
            np.testing.assert_array_equal(a, b)

    def test_frontier(self):
        mu, cov = m.estimates(self.p, self.p.index.get_loc("2023-12-11"))
        f = m.frontier(mu, cov)
        self.assertGreaterEqual(f.Risk.diff().min(), -1e-7)
        np.testing.assert_allclose(f[m.ASSETS].sum(axis=1), 1)
        self.assertLessEqual(f.Risk.min(), np.sqrt(m.EQUAL @ cov @ m.EQUAL))
