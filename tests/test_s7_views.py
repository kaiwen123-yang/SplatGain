import csv
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.s7_views import measures, ROOMS, SEEDS


class ViewAudit(unittest.TestCase):
    def test_regions_and_misses(self):
        q = SimpleNamespace(depth=np.array([[.5, .8, 0.]]), rgb=np.zeros((1,3,3)),
                            mask=np.array([[False, True, True]]))
        m, d = measures(np.array([[np.inf,.83,.4]]), np.ones_like(q.rgb), q)
        self.assertEqual((m["all_miss"], m["edge_rays"], m["obj_rays"], m["obj_ok2"]),(1,2,1,0))
        self.assertEqual((m["sse"],m["all_sse"],m["obj_sse"]),(9,6,3))
        np.testing.assert_array_equal(d,[[0,1,0]])
        q.mask = None
        self.assertEqual(measures(q.depth,q.rgb,q)[0]["obj_sse"],"")

    def test_replay(self):
        with (Path(__file__).resolve().parents[1]/"results/s7/views.csv").open(encoding="utf8") as f:
            all_rows = list(csv.DictReader(f))
        self.assertEqual(len(all_rows),38*14*2)
        keep = {(r["room"],r["clock"],r["query"]):r for r in all_rows if r["arm"]=="keep"}
        for r in all_rows:
            old = keep[r["room"],r["clock"],r["query"]]
            self.assertEqual(int(r["all_ok10"])-int(old["all_ok10"]),int(r["repair"])-int(r["harm"]))
            for key in ("all_rays","edge_rays","obj_rays"):
                self.assertEqual(r[key],old[key])
        for room in ROOMS[1:]:
            rows = [r for r in all_rows if r["room"]==room and r["clock"]=="final"]
            def err(key):
                return sum(float(r["obj_sse"]) for r in rows if r["arm"]==key)
            for seed in SEEDS:
                self.assertGreater(err(f"fixed_middle2_{seed}"), err("keep"))
