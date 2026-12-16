import unittest

from experiments.v3_track_stamps import audit


class ReferenceStamps(unittest.TestCase):
    def test_ambiguous_pose_is_not_an_unmatched_sensor(self):
        identity = [0., 0., 0., 0., 0., 0., 1.]
        shifted = [.001, 0., 0., 0., 0., 0., -1.]
        packets = [(float(i), float(i), "") for i in range(40)]
        clean = {float(i): identity for i in range(40) if i not in (2, 39)}
        clean[2.005] = shifted
        repeated = {t: [(10, identity), (11, shifted)] for t in (2., 39.)}
        rows, checks, changed = audit("fixture", packets, clean, repeated)
        self.assertEqual(rows[0]["first_last_mm"], 1.)
        self.assertAlmostEqual(rows[0]["first_last_deg"], 0.)
        data = {r["subset"]: r for r in checks}
        self.assertEqual(data["all"]["reassigned"], 1)
        self.assertEqual(data["sensor40"]["lost"], 0)
        self.assertEqual(data["all"]["lost"], 1)
        self.assertEqual(data["query_in_all"]["lost"], 1)
        self.assertEqual(data["map_in_all"]["changed"], 0)
        self.assertEqual(len(changed), 4)
