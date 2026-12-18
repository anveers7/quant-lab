import unittest

from main import backtest, features, fit, probability


class Tests(unittest.TestCase):
    def test_costs(self):
        curve, worst, orders = backtest([0, 0, 0.1], [1, 1, 0], 0.01)
        self.assertEqual(orders, 2)
        self.assertAlmostEqual(curve[-1], 0.99**2)
        self.assertAlmostEqual(worst, 0.99**2 - 1)

    def test_future(self):
        history = list(range(1, 21))
        self.assertEqual(features(history, 19), features(history + [500], 19))

    def test_learning(self):
        x = [1, 1, 0, 0]
        weights = fit([(x, 1), ([1, -1, 0, 0], 0)])
        self.assertGreater(probability(weights, x), 0.5)
