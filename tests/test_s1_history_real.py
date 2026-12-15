"""Causality, geometry, controls and accounting for real-history diagnostics."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.s1_history_real import (
    classify, expand, lift, opportunities, project, removals, render, select, summary, valid,
)
from splatgain.real.sequence import Frame


def frame(time, depth):
    depth = np.asarray(depth, dtype=np.float32)
    return Frame(str(time), time, np.eye(3), np.eye(4), np.zeros((*depth.shape, 3)), depth)


class HistoryChecks(unittest.TestCase):
    def test_pose_skew_clipping_and_nearest_hit(self):
        view = frame(0, [[1, 0, 2], [0, 3, 0]])
        view.K[:2] = [[2., .25, 1.], [0., 2., 1.]]
        view.pose[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        view.pose[:3, 3] = [2., .5, .1]
        xyz = lift(view, valid(view.depth))
        expected = np.where(view.depth > 0, view.depth, np.inf)
        np.testing.assert_allclose(render(xyz, view), expected)
        self.assertEqual(project(xyz, view, -1)[0].tolist(), [False, True, True])
        self.assertEqual(project(xyz, view, 1)[0].tolist(), [True, False, True])
        self.assertEqual(project(np.array([[2., .5, -.1]]), view)[0].tolist(), [False])
        np.testing.assert_allclose(expand(expected), [[1, 1, 2], [1, 1, 2]])

    def test_gate_same_count_by_type_and_chronology(self):
        a = frame(1, np.full((2, 24), 2.))
        b = frame(2, np.tile([2., 1., 0.], (2, 8)))
        c = frame(3, np.repeat([[0.], [1.]], 24, axis=1))
        _, xyz, arms, counts = select(a, b, c, 42)
        for name, mask in classify(xyz, c).items():
            self.assertEqual(counts[name], {"all": 24, "supported": 8})
            for arm in ["spread", "shift-8", "shift+8", "random", "supported"]:
                self.assertEqual((mask & arms[arm]).sum(), 8)
        self.assertFalse(np.array_equal(arms["supported"], arms["shift+8"]))
        with self.assertRaises(ValueError):
            select(b, a, c, 42)
        _, _, empty, _ = select(a, b, frame(3, a.depth), 42)
        self.assertTrue(all(not m.any() for m in empty.values()))

    def test_removal_veto_missing_or_near_neighbor(self):
        a, b, c = [frame(i, np.full((3, 3), 2.)) for i in range(3)]
        c.depth[1, 1] = 1.
        for center, neighbor, expected in [(2., 2., [1, 1, 1]), (2., 1., [1, 1, 0]),
                                           (2., 0., [1, 1, 0]), (1., 2., [1, 0, 0])]:
            b.depth[1, 1], b.depth[0, 0] = center, neighbor
            actions = removals(lift(c, valid(c.depth)), np.array([[2., 2., 2.]]), a, b, c)
            self.assertEqual([m.sum() for m in actions.values()], expected)

    def test_reachable_bound_includes_depth_collisions(self):
        q = frame(3, [[2., 2., 2., 2.]])
        base = np.array([[0., 0., 1.], [3., 0., 3.], [9., 0., 3.]])
        pool = np.array([[0., 0., 2.], [1., 0., 1.], [2., 0., 2.], [4., 0., 2.]])
        old = render(base, q)
        row = opportunities(base, pool, q, old, {"all": q.depth > 0})["all"]
        self.assertEqual((row["blocked_history"], row["absent"]), (1, 1))
        # A wrong nearer choice can block a correct point. Enumerate every possible subset.
        best = 0
        for bits in range(1 << len(pool)):
            take = (bits >> np.arange(len(pool))) & 1
            depth = np.minimum(old, render(pool[take.astype(bool)], q))
            best = max(best, np.sum(abs(depth - q.depth) <= .1))
        self.assertEqual(row["reachable_add"], best)
        self.assertEqual(best, 2)

    def test_published_margins_and_oracle_partition(self):
        report = json.loads((ROOT / "results/s1/history_real.json").read_text(encoding="utf8"))
        for name, n in [("bonn", 8), ("vista", 12)]:
            data = report["scenes"][name]
            self.assertEqual(len(data["views"]), n)
            p = data["pooled"]
            for zone, arms in p["10cm"].items():
                oracle = data["diagnostic"][zone]
                base = np.asarray(arms["all"]["matrix"]).sum(1)
                self.assertEqual(base.sum() - base[1], oracle["reachable_add"] +
                                 oracle["blocked_either"] + oracle["absent"])
                for row in arms.values():
                    matrix = np.asarray(row["matrix"])
                    np.testing.assert_array_equal(matrix.sum(1), base)
                    self.assertEqual(summary(matrix), row)
                    self.assertLessEqual(row["gain"], oracle["reachable_add"])
                    self.assertEqual(np.triu(matrix, 1).sum(), 0)
                for row in p["removal_10cm"][zone].values():
                    matrix = np.asarray(row["matrix"])
                    np.testing.assert_array_equal(matrix.sum(1), np.asarray(arms["supported"]["matrix"]).sum(0))
                    self.assertEqual(np.tril(matrix, -1).sum(), 0)
            for variant in ("10cm", "removal_10cm"):
                for arm, row in p[variant]["full"].items():
                    matrices = [v["full_10cm"][arm]["matrix"] for v in data["views"]]
                    np.testing.assert_array_equal(np.sum(matrices, axis=0), row["matrix"])


if __name__ == "__main__":
    unittest.main()
