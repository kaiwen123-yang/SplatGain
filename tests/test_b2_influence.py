"""Regression check for the paired event attribution and geometry side effects."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.b2_influence import ROOT, build, read


class InfluenceTest(unittest.TestCase):
    def test_published_influence(self):
        report = build()
        self.assertEqual(report, read(ROOT/"b2/influence.json"))
        data = report["contrasts"]
        for sections in data.values():
            for section in sections.values():
                summary = section["frozen_summary"]
                self.assertEqual(summary["win"] + summary["loss"] + summary["tie"], summary["n"])
                for row in section["frozen_events"]:
                    if "parts" in row:
                        self.assertEqual(sum(row["parts"].values()), row["delta"])
        x = data["primary"]["vista"]["frozen_summary"]
        self.assertEqual((x["total"], x["max_positive_event"], x["without_max_positive"]), (22, 12, -9))
        self.assertIsNone(data["extra"]["vista_new"]["frozen_summary"]["without_max_positive"])
        self.assertIsNone(data["primary"]["bonn"]["terminal_vs_b1"]["interaction"]["10"]["object"])
        full = data["extra"]["vista_new"]["terminal_vs_b1"]["top36_fill"]["10"]["full"]
        self.assertEqual(full["delta"], dict(near=237, correct=13, far=-226, miss=-24))
