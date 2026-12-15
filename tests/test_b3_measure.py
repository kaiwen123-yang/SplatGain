"""Counterexamples and public aggregate checks for B3 measure sensitivity."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.b3_measure import compare, describe, reindex, replicate_rays, targets


def fixture():
    # A and B share a group; C is separate. Candidate zero fixes A and harms B.
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0., .07, .16]
    tables = np.zeros((48, 3, 4, 4), int)
    tables[:, :, 1, 1] = 1
    tables[:, :, 0, 0] = 1
    tables[0, 0, 1, 1] = 0
    tables[0, 0, 2, 1] = 1
    tables[0, 1, 0, 0] = 0
    tables[0, 1, 1, 0] = 1
    return dict(single=tables, double=tables[:1].copy(), full_counts=tables[0].sum(1),
                edges=np.array([[0, 1]]), poses=poses, nref=np.full(3, 2, dtype=int),
                query_ids=np.array(["a", "b", "c"]))


class SensitivityTests(unittest.TestCase):
    def test_replicated_view_changes_within_group_average(self):
        d = fixture()
        score = lambda data: targets(data, "grouped")["m"][0]
        self.assertEqual(score(d), 0.)
        self.assertEqual(score(reindex(d, [0, 1, 2, 0])), 0.)
        self.assertGreater(score(reindex(d, [0, 1, 2, 0], fresh_id=True)), 0.)
        self.assertEqual(score(reindex(d, [0, 1, 2, 0, 1], fresh_id=True)), 0.)
        self.assertEqual(score(replicate_rays(d, [0])), 0.)
        self.assertGreater(targets(replicate_rays(d, [0]), "pooled")["m"][0], 0.)

    def test_order_and_cost_are_independent_changes(self):
        d = fixture()
        first = targets(d, "grouped")
        rev = targets(reindex(d, [2, 1, 0]), "grouped")
        cost = targets(d, "risk")
        self.assertEqual(first["groups"], [[0, 1], [2]])
        self.assertGreater(rev["m"][0], 0.)
        np.testing.assert_array_equal(cost["view_mass"], first["view_mass"])
        self.assertLess(cost["m"][0], 0.)
        audit = describe([d])
        self.assertEqual(audit["mass"]["views"]["cancellation"], 1)
        self.assertEqual(audit["mass"]["views"]["no_mass"], 47)

    def test_ranking_ties_are_not_inversions(self):
        a = np.zeros((1, 48))
        b = a.copy()
        b[0, -1] = 1.
        tie = compare(a, b)
        self.assertEqual((tie["changes"], tie["replaced_slots"]), (1, 1))
        self.assertEqual((tie["inversions"], tie["ties_broken"]), (0, 47))
        self.assertEqual(tie["changes_without_cut_ties"], 0)
        with self.assertRaises(ValueError):
            compare(a, np.full_like(a, np.nan))

    def test_released_counts(self):
        result = json.loads((ROOT / "results/b3/measure.json").read_text(encoding="utf8"))
        for s, events, support in [("bonn", 23, 146380), ("vista", 35, 227477)]:
            part = result["scenes"][s]
            self.assertEqual(part["events"], events)
            self.assertEqual(sum(part["camera_measure"]["group_support"]), support)
            self.assertEqual(part["contrasts"]["raw_to_pooled"]["changes"], 0)
            for mode, mass in part["mass"].items():
                self.assertEqual(mass["no_mass"] + mass["cancellation"] +
                                 mass["positive"] + mass["negative"], events * 48)
            for contrast in part["contrasts"].values():
                m = np.array(contrast["sign_matrix"])
                self.assertEqual(m.sum(), events * 48)
                self.assertEqual(m[0, 2]+m[2, 0], contrast["strict_flips"])
                self.assertLessEqual(contrast["inversions"], contrast["strict_pairs"])
            for key in ("same_id", "double_all_rays", "new_id_whole_group"):
                for mode in ("grouped", "risk"):
                    self.assertLess(part["sensitivity"][key][mode]["max_abs_delta"], 1e-9)
