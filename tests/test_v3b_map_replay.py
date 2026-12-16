"""Causality and paired denominator checks for stage-two map replays."""
from pathlib import Path
from copy import copy
from dataclasses import replace
import csv
import sys
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src"), str(ROOT/"tests")]
from experiments.v3b_map_replay import split_views, isolate
from test_v3b_map_guard import view
from splatgain.seedmap import SeedMap


def rows(name):
    with (ROOT/"results"/"v3b"/"map"/"live"/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Clock(unittest.TestCase):
    def test_disjoint_and_protected_rows(self):
        frames = [view(i) for i in range(12)]
        fit, held = split_views(frames)
        self.assertTrue({x.time for x in fit}.isdisjoint({x.time for x in held}))
        self.assertLess(max(x.time for x in held), fit[-2].time)
        base = SeedMap()
        base.update(view(0))
        edit = copy(base)
        edit.field = replace(base.field, center=base.field.center+.002, rgb=base.field.rgb+.03)
        fixed, centre = [isolate(base, edit, mode) for mode in ("locked", "centre")]
        torch.testing.assert_close(fixed.field.center, base.field.center)
        torch.testing.assert_close(fixed.field.rgb, edit.field.rgb)
        torch.testing.assert_close(centre.field.center, edit.field.center)
        torch.testing.assert_close(centre.field.rgb, base.field.rgb)

    def test_holdout_never_used(self):
        log = rows("events.csv")
        self.assertEqual(len(log), 1672)
        proposals = {}
        for item in log:
            t = int(item["index"])
            fit = set(map(int, item["fit"].split()))
            witnesses = set(map(int, item["validation"].split()))
            self.assertFalse(any(k > t or k % 8 or (k+1) % 40 == 0 for k in fit | witnesses))
            if fit:
                self.assertIn(t, fit)
                proposals[item["case"], item["arm"], t] = fit
            if item["stage"] in ("review", "delayed"):
                source = int(item["source"])
                self.assertFalse(proposals[item["case"], item["arm"], source] & witnesses)
                self.assertEqual(int(item["reviewed"]), int(item["accepted"])+int(item["reverted"]))
                if item["stage"] == "delayed":
                    self.assertGreater(t, source)
                    self.assertIn(t, witnesses)

    def test_same_readout(self):
        log = rows("scores.csv")
        self.assertEqual(len(log), 1428)
        support = {}
        base = {(r["case"], r["renderer"], r["clock"], r["index"]): r for r in log if r["arm"] == "base"}
        for item in log:
            self.assertEqual(item["status"], "ok")
            key = item["case"], item["clock"], item["index"]
            values = item["valid"], item["edge"], item["channels"]
            self.assertEqual(support.setdefault(key, values), values)
            ref = base[item["case"], item["renderer"], item["clock"], item["index"]]
            self.assertEqual(int(item["ok2"])-int(ref["ok2"]),
                             int(item["repaired2"])-int(item["damaged2"]))


if __name__ == "__main__":
    unittest.main()
