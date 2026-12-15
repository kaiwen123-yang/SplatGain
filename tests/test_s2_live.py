import json
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"results"


class LiveTest(unittest.TestCase):
    def test_stream_and_frozen_identity(self):
        r = json.loads((ROOT/"s2/live.json").read_bytes())
        previous = json.loads((ROOT/"s1/transfer.json").read_bytes())
        self.assertEqual(previous["inputs"],r["inputs"])
        self.assertEqual(len(r["arms"]),12)
        base = r["arms"]["keep"]
        self.assertEqual(len(base["events"]),18)
        for name,arm in r["arms"].items():
            self.assertEqual(base["centres"],arm["centres"])
            events = arm["events"]
            self.assertEqual([i for i,e in enumerate(events) if "edit" in e],list(range(2,18,3)))
            self.assertEqual([e["uid"] for e in events],[e["uid"] for e in base["events"]])
            self.assertAlmostEqual(np.mean([e["ms"] for e in events]),arm["mean_ms"])
            self.assertEqual(arm["arrival"]["per_view"][-1],arm["final"]["per_view"][-1])
            for stage in ("arrival","final"):
                for cm in ("10","5"):
                    matrix = arm[stage]["paired"][cm]
                    np.testing.assert_array_equal(np.sum(matrix,0),arm[stage]["counts"][cm])
                    np.testing.assert_array_equal(np.sum(matrix,1),base[stage]["counts"][cm])

    def test_shadow_intervention(self):
        arms = json.loads((ROOT/"s2/live.json").read_bytes())["arms"]
        for i in (11,29,47):
            a,b = arms[f"coupled_{i}"],arms[f"shadow_coupled_{i}"]
            self.assertEqual(a["weights"],b["weights"])
            self.assertEqual(a["events"][2]["edit"]["actions"],b["events"][2]["edit"]["actions"])
            self.assertEqual(a["events"][2]["state"],b["events"][2]["state"])
            self.assertTrue(any(a["events"][k]["state"]!=b["events"][k]["state"]
                                for k in range(5,18,3)))
