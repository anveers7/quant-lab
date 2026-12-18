import unittest

import numpy as np
import pandas as pd
from phase6 import ROOT, growth, positions


class Rules(unittest.TestCase):
    def test_hold_across_refit(self):
        a, state = positions([0.7, 0.1], 0, 5)
        b, _ = positions([0.1] * 4, 0, 5, state)
        np.testing.assert_array_equal(np.r_[a, b], [1, 1, 1, 1, 1, 0])

    def test_thresholds(self):
        path, _ = positions([0.60, 0.61, 0.48, 0.40, 0.39], 0.1, 1)
        np.testing.assert_array_equal(path, [0, 1, 1, 1, 0])

    def test_fees(self):
        factors, n = growth(np.array([1, 1, 0]), np.zeros(3), 0.01)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(factors.prod(), 0.99**2)

    def test_reproduction(self):
        old = pd.read_csv(ROOT / "phase4_predictions.csv")
        new = pd.read_csv(ROOT / "phase6_results/daily.csv")
        for col, original in [("Signal", "Signal date"), ("Entry", "Entry"), ("End", "End")]:
            self.assertEqual(new[col].tolist(), old[original].tolist())
        for col, original in [
            ("Original probability", "Decision tree"),
            ("Original tree wealth", "Decision tree wealth"),
            ("Buy and hold wealth", "Buy and hold wealth"),
        ]:
            np.testing.assert_allclose(new[col], old[original])
        picked = pd.read_csv(ROOT / "phase6_results/choices.csv")
        assert (picked.ValidationEnd < picked.FirstSignal).all()
