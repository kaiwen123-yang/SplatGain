"""Checks on the translation-only sensitivity test, independent of local RGB-D files."""
import unittest
import numpy as np

from experiments.s1_scale_replay import FACTOR, ROOT, METHODS, counts, load, scaled
from splatgain.real.sequence import Frame


class ScaleReplayTests(unittest.TestCase):
    def test_translation_only_with_nonzero_origin(self):
        pose = np.array([[0., -1., 0., 7.], [1., 0., 0., 11.],
                         [0., 0., 1., 3.], [0., 0., 0., 1.]])
        saved = pose.copy()
        origin = np.array([2., 1., -1.])
        f = Frame("a", .1, np.eye(3), pose, np.ones((1, 1, 3)), np.ones((1, 1)))
        g = scaled(f, origin)
        np.testing.assert_array_equal(pose, saved)
        np.testing.assert_array_equal(g.pose[:, :3], saved[:, :3])
        np.testing.assert_allclose(g.pose[:3, 3], [3.28, 3.56, .024])
        self.assertIs(f.depth, g.depth)
        self.assertIs(f.rgb, g.rgb)
        self.assertIs(f.K, g.K)

    def test_published_support_and_sums(self):
        audit = load(ROOT / "results/s1/scale_replay.json")
        self.assertEqual(audit["translation_scale"], FACTOR)
        self.assertEqual(set(audit["clips"]), {"vista", "vista_new", "vista_b3"})
        for clip in audit["clips"].values():
            for arm in ("original", "scale0256"):
                for cm in ("10", "5"):
                    for region in ("full", "object", "edge"):
                        ref = clip["original"]["final"]["10"][region]["valid"]
                        for when in ("prefix", "final"):
                            table = clip[arm][when][cm][region]
                            self.assertEqual(table["valid"], ref)
                            self.assertEqual(len(table["per_query"]), len(clip["queries"]))
                            for m in METHODS:
                                matrix = np.array(table["transitions"][m])
                                self.assertEqual(matrix.sum(), ref)
                                self.assertEqual(counts(matrix), table["methods"][m])
                                np.testing.assert_array_equal(matrix.sum(1), table["methods"]["b1"]["states"])
                                for key, value in table["methods"][m].items():
                                    total = np.sum([row[m][key] for row in table["per_query"]], axis=0)
                                    np.testing.assert_array_equal(total, value)
                        a = clip[arm]["prefix"][cm][region]["per_query"][-1]
                        b = clip[arm]["final"][cm][region]["per_query"][-1]
                        self.assertEqual(a, b)

    def test_route_collapse_is_observed(self):
        for clip in load(ROOT / "results/s1/scale_replay.json")["clips"].values():
            arm = clip["scale0256"]
            diag = arm["diagnostics"]
            self.assertEqual(diag["model_calls"]["route_interaction_fill"], 0)
            self.assertEqual(diag["route_same_as_simple"], clip["prefix_updates"][-1])
            self.assertEqual(arm["final_hash"]["top36_fill"], arm["final_hash"]["route_interaction_fill"])
            self.assertLess(max(diag["selected"]["route_interaction_fill"]), 48)
