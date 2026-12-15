"""Check selection visibility, quota math and published scores."""
from itertools import combinations, product
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.s1_retrieval import (
    choose, expected_cap, features, fit, history, render, rescale, score,
)
from splatgain.real.sequence import Frame


def frame(i):
    depth = np.ones((4, 5))
    pose = np.eye(4)
    pose[0, 3] = i * .01 + 1.
    return Frame(str(i), i, np.eye(3), pose, np.zeros((4, 5, 3)), depth)


class Retrieval(unittest.TestCase):
    def test_pool_causality_and_cached_descriptor(self):
        frames = [frame(i) for i in range(12)]
        pool = history(frames, 10, (0, 0))
        self.assertEqual([p.time for p in pool], list(range(9, 1, -1)))
        pairs, x = features(pool, frames[10])
        for f in pool:
            f.depth[1::2] = 7.
            f.depth[:, 1::2] = 7.
        np.testing.assert_array_equal(x, features(pool, frames[10])[1])
        self.assertEqual(len(pairs), 28)
        self.assertEqual(choose(x, np.zeros(x.shape[1]), 0)["baseline"], 27)
        with self.assertRaises(ValueError):
            features(pool, frames[9])
        with self.assertRaises(ValueError):
            score(pool, frames[10], frames[9], pairs)

    def test_pose_shifts_keep_inter_history_geometry(self):
        frames = [frame(i) for i in range(4)]
        a, b = history(frames, 2, (.05, 3))
        np.testing.assert_allclose(np.linalg.inv(a.pose) @ b.pose,
                                   np.linalg.inv(frames[1].pose) @ frames[0].pose, atol=1.e-12)
        scaled = rescale(frames, frames[0].pose[:3, 3])
        np.testing.assert_allclose(scaled[0].pose, frames[0].pose)
        self.assertAlmostEqual(scaled[-1].pose[0, 3], 1. + .03*.256)
        self.assertAlmostEqual(frames[-1].pose[0, 3], 1.03)
        np.testing.assert_array_equal(scaled[-1].pose[:3, :3], frames[-1].pose[:3, :3])

    def test_leave_one_scene_out(self):
        x = np.array([[-1., 0.], [1., 0.]])
        data = {"A": [(x, x[:, 0])], "B": [(x, x[:, 0])]}
        coef, _ = fit(data, "A")
        data["A"] = [(x, -500 * x[:, 0])]
        coef2, info = fit(data, "A")
        np.testing.assert_array_equal(coef, coef2)
        self.assertEqual(info["train"], ["B"])

    def test_exact_cap_against_enumeration_with_collisions(self):
        q = frame(0)
        q.pose[0, 3] = 0
        old = np.full(q.size, np.inf)
        old[0, 0] = 1.
        old[0, 2] = .5
        points = [np.array([[0., 0., .3], [1., 0., 1.], [.5, 0., .5], [1., 0., 1.]]),
                  np.array([[0., 0., .2], [1., 0., 1.], [2., 0., 1.]])]
        mean = expected_cap(points, old, q, [(0, 1)], quota=2)[0]
        truth = []
        before = abs(old - 1.) <= .1
        for a, b in product(*(combinations(p, 2) for p in points)):
            new = np.minimum(render(np.vstack([*a, *b]), q), old)
            after = abs(new - 1.) <= .1
            truth.append([after.sum() - before.sum(), (~before & after).sum(),
                          (before & ~after).sum(), (new < .9).sum() - (old < .9).sum()])
        np.testing.assert_allclose(mean, np.mean(truth, axis=0))

    def test_receipts(self):
        results = json.loads((ROOT / "results/s1/retrieval.json").read_text(encoding="utf8"))
        for name, info in results["scenes"].items():
            self.assertNotIn(name, info["model"]["train"])
            self.assertEqual("scale256" in info["conditions"], name != "bonn")
            for key, condition in info["conditions"].items():
                rows = {k: [] for k in condition["pooled"]}
                for i, e in enumerate(condition["events"]):
                    scores = np.asarray(e["scores"])
                    self.assertEqual(len(scores), len(list(combinations(e["pool"], 2))))
                    self.assertEqual(e["pool"], info["conditions"]["nominal"]["events"][i]["pool"])
                    self.assertEqual(e["hindsight"], scores[:, 0].argmax())
                    np.testing.assert_array_equal(scores[:, 0], scores[:, 1] - scores[:, 2])
                    if key == "cap256":
                        self.assertTrue(np.all(scores[:, -1] == 512))
                    for policy, j in {**e["choices"], "hindsight": e["hindsight"]}.items():
                        rows[policy].append(scores[j])
                for policy, batch in rows.items():
                    total = np.sum(batch, axis=0)
                    self.assertEqual(condition["pooled"][policy], dict(zip(results["metrics"], total)))

    def test_scaled_budget_cross(self):
        report = json.loads((ROOT / "results/s1/retrieval.json").read_text(encoding="utf8"))
        for name, scene in report["scenes"].items():
            cross = scene["scaled_cross"]
            source = scene["conditions"]["nominal" if name == "bonn" else "scale256"]
            self.assertEqual(scene["model"], cross["models"]["ridge"])
            for model in cross["models"].values():
                self.assertNotIn(name, model["train"])
                self.assertEqual(len(model["train"]), 3)
            for mode, pooled in cross["totals"].items():
                counts = {k: np.zeros(len(v)) for k, v in pooled.items()}
                for e, old in zip(cross["events"], source["events"], strict=True):
                    self.assertEqual(e["query"], old["query"])
                    for choice, idx in old["choices"].items():
                        self.assertEqual(e["choices"][choice], idx)
                    scores = np.asarray(old["scores"] if mode == "all" else e[mode])
                    if mode == "draw":
                        self.assertTrue(np.all(scores[:, -1] == 512))
                    np.testing.assert_allclose(scores[:, 0], scores[:, 1]-scores[:, 2], atol=2.e-8)
                    best = e["hindsight"][mode]
                    self.assertAlmostEqual(scores[best, 0], scores[:, 0].max())
                    for arm, j in {**e["choices"], "hindsight": best}.items():
                        counts[arm] += scores[j]
                    if scores[best, 0] > 0:
                        counts["hindsight_or_skip"] += scores[best]
                for arm in pooled:
                    np.testing.assert_allclose(counts[arm], pooled[arm], rtol=0., atol=1.e-6)


if __name__ == "__main__":
    unittest.main()
