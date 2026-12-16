import unittest

from experiments.v3_track_all import ARMS, METRICS, SCENES, aggregate


class Macro(unittest.TestCase):
    def test_equal_sequences_not_equal_frames(self):
        table = []
        for i, scene in enumerate(SCENES):
            for arm in ARMS:
                r = dict(scene=scene, arm=arm, first_index=0, matched=i+2, attempted=i+3, accepted=i+3)
                r.update({k: (i+1)*(.5 if arm == "C3" else 1.) for k in METRICS})
                table.append(r)
        result = {r["arm"]: r for r in aggregate(table)}
        self.assertAlmostEqual(result["C0"]["ate_rmse_m"], 4.)
        self.assertAlmostEqual(result["C3"]["ate_rmse_m"], 2.)
        self.assertEqual(result["C3"]["first_m_lower"], 7)
        self.assertEqual(result["C2"]["first_deg_higher"], 0)
        with self.assertRaises(ValueError):
            list(aggregate(table[1:]))
        table[-1]["matched"] -= 1
        with self.assertRaises(ValueError):
            list(aggregate(table))

    def test_split_conflicts_before_reading_reference(self):
        from experiments.v3_track_all import link_summary
        event = dict(status="keyframe", decision="accept", conflict_mm="20", conflict_deg="1",
                     C0_mm="5", C1_mm="6", C3_mm="3", C0_deg="0.1", C1_deg="0.2", C3_deg="0.4")
        rows = [event, dict(event, conflict_mm="22"), dict(event, conflict_deg="1.1", C0_mm="")]
        kept, rejected, accepted = link_summary("fixture", rows)
        self.assertEqual(kept["triggers"], 1)
        self.assertEqual(rejected["triggers"], 2)
        self.assertEqual(rejected["matched"], 1)
        self.assertEqual(accepted["mm_lower"], 2)
        self.assertEqual(accepted["deg_higher"], 2)

    def test_missing_query_remains_in_timeline(self):
        from experiments.v3_track_all import query_support
        packets = [(i*.1, i*.1, "") for i in range(80)]
        truth = {i*.1: 1 for i in range(80) if i != 39}
        rows = list(query_support("fixture", packets, truth))
        self.assertEqual([v["index"] for v in rows], [39, 79])
        self.assertEqual([v["status"] for v in rows], ["missing_reference", "ok"])
        self.assertEqual(rows[0]["reference_time"], "")
