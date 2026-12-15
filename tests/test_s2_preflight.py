import json
from pathlib import Path
import unittest


class PreflightChecks(unittest.TestCase):
    def test_save_restore_and_dispatch(self):
        r = json.loads((Path(__file__).resolve().parents[1]/"results/s2/preflight.json").read_bytes())
        s,l = r["configs"]
        self.assertEqual([s["blocks"],s["width"],l["blocks"],l["width"]],[6,32,6,768])
        self.assertTrue(s["checkpoint"]["bitwise"])
        self.assertEqual(len(s["map_write"]),6)
        self.assertNotIn("office",r["rooms"])
        self.assertNotIn("vista_b3",r["rooms"])
        self.assertTrue(all(t["edited"]>0 and t["z_changed"]>0 for t in s["map_write"]))
        for m in (s,l):
            self.assertLessEqual(m["training_peak"],m["reserved_peak"])
            self.assertGreater(m["training_peak"],m["parameters"]*4)
            self.assertGreater(m["last"]["gradient"],0.)
            self.assertAlmostEqual(m["effective_steps_s"],1000/m["timing"]["total_ms"]["mean"])
