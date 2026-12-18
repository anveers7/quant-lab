import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import daily
import paper
import schedule_mac as mac


class DailyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "virtual_account.sqlite3"
        self.p = pd.read_csv(paper.ROOT / "data/replay.csv", index_col=0, parse_dates=[0])
        paper.account(self.p.iloc[:-3], 10000, self.db)
        self.sent = []

    def test_catchup(self):
        first = daily.update(self.root, lambda: self.p, self.sent.append)
        old = paper.account(path=self.db)
        second = daily.update(self.root, lambda: self.p, self.sent.append)
        self.assertEqual((first["Status"], second["Status"]), ("Updated", "Unchanged"))
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(old, paper.account(path=self.db))
        self.assertEqual(len(old["daily"]), 4)

    def test_failure(self):
        old = paper.account(path=self.db)

        def fail():
            raise OSError("offline")

        self.assertEqual(daily.update(self.root, fail, self.sent.append)["Status"], "Error")
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(old, paper.account(path=self.db))

    def test_schedule(self):
        jobs = mac.config()["StartCalendarInterval"]
        self.assertEqual(
            {(j["Weekday"], j["Hour"], j["Minute"]) for j in jobs},
            {(d, h, 30) for d in range(1, 6) for h in [17, 19]},
        )

    def test_install_remove(self):
        file = self.root / "qa.plist"
        with (
            patch.object(mac, "FILE", file),
            patch.object(paper, "HOME", self.root),
            patch.object(paper, "account", return_value=True),
            patch.object(mac, "ctl") as ctl,
        ):
            ctl.return_value.returncode = 0
            mac.enable()
            self.assertTrue(file.exists())
            mac.disable()
            self.assertFalse(file.exists())
            self.assertTrue(self.db.exists())
