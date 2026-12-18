import unittest

import main
from historical import indicators, parse


class History(unittest.TestCase):
    def test_windows(self):
        rows = list(indicators([(i, i + 1) for i in range(50)]))
        self.assertEqual(rows[1][2], 1)
        self.assertIsNone(rows[19][-1])
        self.assertAlmostEqual(rows[19][3], 10.5)
        self.assertEqual(rows[-1][4], 25.5)
        self.assertEqual(list(indicators([(i, 2) for i in range(21)]))[-1][-1], 0)

    def test_csv(self):
        rows = main.load_prices()[1][:300]
        raw = "observation_date,SP500\n1999-01-01,.\n"
        raw += "".join(f"{d},{p}\n" for d, p in reversed(rows))
        self.assertEqual(parse(raw), rows)
