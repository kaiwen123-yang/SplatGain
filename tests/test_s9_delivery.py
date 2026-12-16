import unittest

from experiments.s9_delivery import ROOT, read, report, resolve, timely


class DeliveryAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(report(ROOT/"results/s8"))
        cls.cuda = {(r["room"], r["arm"]): r for r in cls.rows
                    if r["device"] == "cuda" and r["clock"] == "capture"}

    def test_reproduces_file_and_denominators(self):
        self.assertEqual(len(self.rows), 75)
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in self.rows],
                         read(ROOT/"results/s9/delivery.csv"))
        for r in self.rows:
            self.assertEqual(r["inputs"], 2*r["distinct_inputs"])
            self.assertEqual(r["queries"], 2*r["distinct_queries"])
            self.assertEqual(r["queries"], sum(r["query_"+k] for k in
                             ("current_preview", "current_commit", "older", "empty")))
            self.assertLessEqual(r["edit_preview_renders150"]+r["edit_refined_renders150"],
                                 min(r["edit_slots"], r["renders150"]))
            self.assertLessEqual(r["edit_refined_renders150"], r["commits150"])

    def test_commit_is_not_a_render(self):
        a = self.cuda["all", "async_attention"]
        self.assertEqual((a["inputs"], a["renders150"], a["edit_slots"], a["commits150"],
                          a["edit_preview_renders150"], a["edit_refined_renders150"]),
                         (84, 82, 28, 28, 26, 0))
        self.assertEqual(self.cuda["all", "sync_attention"]["edit_refined_renders150"], 14)
        b = self.cuda["bonn", "async_attention"]
        self.assertEqual((b["query_current_commit"], b["query_current_preview"], b["query_older"]),
                         (0, 5, 11))
        self.assertEqual(self.cuda["vista_new", "async_attention"]["query_current_commit"], 12)

    def test_same_decision_different_cutoff(self):
        a = self.cuda["all", "async_mlp"]
        self.assertEqual((a["delta10_vs_async_attention"], a["same_history_queries"],
                          a["same_history_different_version"], a["same_history_delta10"]),
                         (2206, 26, 4, 2106))
        b = self.cuda["bonn", "async_mlp"]
        self.assertEqual(b["same_committed_action"], 16)
        self.assertEqual(b["same_history_delta10"], 2106)
        self.assertEqual(b["prefix10"], self.cuda["bonn", "async_attention"]["prefix10"])

    def test_boundaries_and_no_later_frame(self):
        rows = [dict(preview="1", commit="2"), dict(preview="4", commit="5")]
        self.assertEqual(resolve(rows, 1, 0), (0, "empty"))
        self.assertEqual(resolve(rows, 2, 2), (1, "commit"))
        self.assertEqual(resolve(rows, 2, 4), (2, "preview"))
        self.assertEqual(resolve(rows, 1, 5), (1, "commit"))
        self.assertTrue(timely(dict(rgb="1", render="150000001"), "render"))
        self.assertFalse(timely(dict(rgb="1", render="150000002"), "render"))
        self.assertFalse(timely(dict(rgb="1", render=""), "render"))
