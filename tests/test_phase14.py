import unittest

import numpy as np
import pandas as pd
import phase14 as m


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = m.prices()
        cls.d, cls.profiles, cls.transitions = m.infer(cls.p)
        cls.table = m.evaluate(cls.d)

    def test_timing(self):
        self.assertEqual(len(self.d), 753)
        self.assertTrue((self.d.index < self.d.Entry).all())
        self.assertTrue((self.d.Entry < self.d.End).all())
        for k, block in self.d.groupby("Block"):
            self.assertTrue(
                (self.profiles.query("Block==@k")["Training end"] < block.index[0]).all()
            )

    def test_future(self):
        p = self.p.copy()
        day = self.d.index[350]
        p.loc[p.index > day] *= np.linspace(1.05, 1.8, (p.index > day).sum())
        alt = m.infer(p)[0]
        cols = m.MODELS + ["P Low", "P Medium", "P High"]
        pd.testing.assert_frame_equal(self.d.loc[:day, cols], alt.loc[:day, cols])

    def test_probabilities(self):
        np.testing.assert_allclose(self.transitions[m.STATES].sum(axis=1), 1)
        np.testing.assert_allclose(self.d[["P Low", "P Medium", "P High"]].sum(axis=1), 1)

    def test_cost_and_benchmark(self):
        actual = self.d["Buy and hold wealth"].iloc[-1]
        self.assertAlmostEqual(actual, self.p.iloc[-1] / self.p.loc["2023-12-11"] / (1 + m.COST))
        _, trades, fee = m.simulate([0.0, 0.0, 0.0], [1.0, 1.0, 0.0])
        np.testing.assert_allclose(trades, [1 / (1 + m.COST), 0, 1])
        np.testing.assert_allclose(fee, m.COST * trades)

    def test_exposure(self):
        for n in m.MODELS:
            self.assertAlmostEqual(
                self.d[n + " target"].mean(), self.d[n + " matched target"].mean()
            )
