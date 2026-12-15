"""Reconstruct support effects without fitting or touching private sensor files."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
try:
    from experiments.s1_supervision import audit, pool, regional_sum
except ImportError as exc:
    if exc.name not in ("torch", "PIL"):
        raise
    audit = None


@unittest.skipIf(audit is None, "Requires optional CPU learning and real-data packages")
class Controls(unittest.TestCase):
    def test_same_render_opposite_labels_and_new_holes(self):
        raw = np.array([2., 0., 2., 1., 9.])
        ref = np.array([1., 1., 0., 1., 1.])
        old = np.ones_like(ref)
        new = np.array([2., 2., 2., np.inf, 2.])
        row = audit(old, new, raw, ref)
        self.assertEqual(row["raw"][1:6], [2, 1, 1, 1, 1])
        self.assertEqual(row["ref"][1:6], [0, 4, -4, 1, 1])
        self.assertEqual(row["ref_zero"][0], 1)
        self.assertEqual(row["ref_only"][0], 2)
        self.assertEqual(row["raw_common"][0], row["ref_common"][0])
        self.assertEqual(row["farther"][2][0], 1)
        self.assertEqual(row["similar"][0][0], 1)

    def test_keep_never_reads_alternate_action(self):
        features = np.arange(3*17).reshape(3, 17)
        self.assertEqual(regional_sum(features, np.zeros(3, dtype=int)), [0, 0, 0])
        self.assertEqual(regional_sum(features, np.array([1, 0, 3])), [48, 50, -2])


class Receipts(unittest.TestCase):
    def test_support_partition_and_replay(self):
        folder = ROOT / "results/s1"
        original = (folder / "patch.json").read_bytes()
        frozen = json.loads(original)["clips"]
        output = json.loads((folder / "supervision.json").read_bytes())
        self.assertEqual(output["patch_sha256"], sha256(original).hexdigest())
        matched = 0
        for name, data in output["clips"].items():
            if audit is not None:
                self.assertEqual(pool(data["events"][:-1]), data["matched"])
            expected = frozen[name]["events"]
            for i, (event, prev) in enumerate(zip(data["events"], expected, strict=True)):
                self.assertEqual(event["query"], prev["uid"])
                matched += i < len(expected)-1
                for policy, rows in event["scores"].items():
                    self.assertEqual("f1" in rows, i < len(expected)-1)
                    self.assertEqual("f3" in rows, i < len(expected)-1)
                    matrix = np.array(prev["rows"][policy]["full_10"])
                    self.assertEqual(rows["query"]["ref"][3], matrix[:, 1].sum()-matrix[1].sum())
                    self.assertEqual(rows["query"]["ref"][5], matrix[1, 3])
                    for view in rows.values():
                        if "ref" not in view:
                            self.assertEqual(name, "bonn")
                            continue
                        for source in ("raw", "ref"):
                            both, unique = view[source+"_common"], view[source+"_only"]
                            np.testing.assert_array_equal(np.add(both, unique), view[source])
                        self.assertEqual(view["raw_common"][0], view["ref_common"][0])
                        self.assertGreaterEqual(view["ref_only"][0], view["ref_zero"][0])
                        signs = sum(np.array(view[k]) for k in ("closer", "similar", "farther"))
                        self.assertEqual(signs.sum(), view["raw_common"][0])
                        for axis, source in [(1, "raw_common"), (0, "ref_common")]:
                            harm, _, gain = signs.sum(axis=axis)
                            self.assertEqual([gain, harm, gain-harm], view[source][1:4])
        self.assertEqual(matched, 28)


if __name__ == "__main__":
    unittest.main()
