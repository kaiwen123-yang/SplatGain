"""Identity, intervention and terminal-score controls. No image assets required."""
import unittest
import numpy as np

from experiments.s1_attribution import Map, Plan, ROOT, State, ids, load, match, specs, transplant
from experiments.s1_attribution_cross import mix
from experiments.s1_attribution_path import splice


def example(keys, bias):
    p = np.zeros((len(keys), 8), dtype=np.float32)
    p[:, 0] = keys % 100
    p[:, 4:8] = bias + np.arange(len(keys))[:, None]
    return Map(State(p, p[:, 4:].astype(float) + .5), keys)


class Identity(unittest.TestCase):
    def test_match_physical_key_not_array_position(self):
        a = example(ids(6, [9, 10], [42]), 1)
        b = example(ids(6, [10, 9], [43]), 8)
        mixed = transplant(a, b, "av")
        np.testing.assert_array_equal(mixed.state.points[:, 7], [9, 8, 3])
        np.testing.assert_array_equal(mixed.state.velocity[:, 3], [9.5, 8.5, 3.5])
        np.testing.assert_array_equal(mixed.state.points[:, 4], [1, 2, 3])
        self.assertEqual(mix([a,b], 0).state.fingerprint, a.state.fingerprint)
        self.assertEqual(mix([a,b], 15).state.fingerprint, b.state.fingerprint)
        self.assertEqual(len(match(a, example(ids(7, [9,10], [42]), 1))[0]), 0)
        self.assertEqual(len(match(a, example(ids(6, [42], [9,10]), 1))[0]), 0)
        b.state.points[0, 0] += 1
        with self.assertRaises(ValueError):
            match(a, b)

    def test_reject_duplicate_and_incompatible_blocks(self):
        with self.assertRaises(ValueError):
            ids(1, [7, 7], [])
        x = Plan(np.zeros((2, 8)), ids(3, [3], [5]), [], np.array([]))
        y = Plan(np.zeros((2, 8)), ids(3, [4], [3]), [], np.array([]))
        self.assertIsNone(splice(x, y))
        np.testing.assert_array_equal(splice(y, x).keys, ids(3, [4], [5]))


class Receipts(unittest.TestCase):
    def test_natural_cases(self):
        data = load(ROOT/"results/s1/attribution.json")["cases"]
        raw = load(ROOT/"results/s1/undo.json")["cases"]
        self.assertEqual(len(data), len(list(specs())))
        self.assertEqual(sum(sum(c["verified"]) for c in data), 72)
        for c in data:
            rows = c["timeline"]
            self.assertEqual(rows[0]["frame"], c["write"])
            self.assertEqual(rows[0]["plans"]["pool_xor"], 0)
            self.assertEqual(rows[0]["plans"]["base_xor"], 0)
            self.assertEqual(rows[0]["plans"]["extra_xor"], c["swapped"] * 2)
            self.assertEqual(rows[0]["states"]["only_simple"], c["swapped"])
            self.assertEqual(rows[0]["states"]["only_force"], c["swapped"])
            self.assertEqual(c["endpoint"]["7"], rows[-1]["live"])
            self.assertEqual(c["endpoint"]["0"]["net"], 0)
            ref = next((r for r in raw if (r["scene"],r["uid"])==(c["scene"],c["query"])), None)
            if ref and c["past"] == c["future"]:
                left, undo = ref["effects"][c["write"]]
                self.assertEqual(rows[-1]["live"]["net"], -undo if c["past"] else left)

    def test_crossed_and_suffix(self):
        full = load(ROOT/"results/s1/attribution_cross.json")["cases"]
        for c in full:
            self.assertEqual([r["mask"] for r in c["rows"]], list(range(16)))
            self.assertEqual(c["move_count"][0], c["move_count"][1])
        paths = load(ROOT/"results/s1/attribution_path.json")["cases"]
        for c in paths:
            rows = c["rows"]
            self.assertEqual(sum(r["change"] for r in rows), rows[-1]["cumulative"]["net"])
            self.assertEqual(c["last_base_extra"]["AA"], rows[-2]["cumulative"])
            self.assertEqual(c["last_base_extra"]["BB"], rows[-1]["cumulative"])
            self.assertEqual(len(c["last_base_switches"]), rows[-1]["plan"]["base_xor"])
            for point in c["last_base_switches"]:
                self.assertEqual([v < .5 for v in point["opacity"]],
                                 [point["added"] == "A", point["added"] == "B"])
