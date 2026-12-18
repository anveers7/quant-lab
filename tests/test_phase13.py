"""Regression tests for boosting. Run via python3 run.py test."""

import unittest

import experiment as e
import numpy as np
import pandas as pd


class Checks(unittest.TestCase):
    def test_chronology(self):
        a = pd.read_csv(e.OUT / "features.csv")
        self.assertTrue((a["Last outcome"] < a["First signal"]).all())
        self.assertEqual(len(a), 3)

    def test_later_labels(self):
        x, r, test, _ = e.inputs()
        split = test[251]
        r.iloc[split - 2 :] = -r.iloc[split - 2 :]
        altered, _ = e.forecast(x, r, test)
        original = pd.read_csv(e.OUT / "predictions.csv")
        np.testing.assert_allclose(
            altered.iloc[:251], original[altered.columns].iloc[:251], atol=1e-8
        )

    def test_predictions(self):
        x, r, test, prior = e.inputs()
        d = pd.read_csv(e.OUT / "predictions.csv", index_col=0, parse_dates=[0])
        self.assertEqual(len(d), 753)
        self.assertTrue(d.index.equals(prior.index))
        prob = d.drop(columns=["Entry", "End", "Return", "Block"])
        self.assertTrue(((prob >= 0) & (prob <= 1)).all().all())
        _, w = e.score(prob, d.Return)
        for model in ["Buy and hold", "Decision tree", "Logistic regression", "Random forest"]:
            np.testing.assert_allclose(w[model], prior[model + " wealth"], atol=1e-10)


if __name__ == "__main__":
    unittest.main(argv=[__file__])
