"""Per-frame capacity must survive resume without changing legacy checkpoints."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from splatgain.real.sequence import Frame, digest
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from splatgain.seedmap import SeedMap


def flat(index):
    return Frame(str(index),float(index),np.diag([60.,60.,1.]),np.eye(4),
                 np.zeros((10,10,3),np.float32),np.full((10,10),1.+index*.2,np.float32))


class DensityChecks(unittest.TestCase):
    @unittest.skipUnless(torch is not None,"requires SeedMap")
    def test_legacy_configuration_unchanged(self):
        m = SeedMap()
        m.update(flat(0))
        expected = digest(np.array("seedmap-v1"),np.array(m.last_time),np.array(m.frames),m.counts,
                          *(v.numpy() for v in vars(m.field).values()))
        self.assertEqual(m.fingerprint,expected)
        self.assertEqual(m.update(flat(1))["added"],48)
        for v in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                SeedMap(max_additions=v)

    @unittest.skipUnless(torch is not None,"requires SeedMap")
    def test_resume_and_isolation(self):
        for quota in (7,48,70,768,3072):
            m = SeedMap(max_additions=quota)
            self.assertEqual(m.update(flat(0))["added"],100)
            self.assertEqual(m.update(flat(1))["added"],min(100,quota))
            with TemporaryDirectory() as folder:
                path = Path(folder)/"snapshot.npz"
                m.save(path)
                restored = SeedMap.load(path)
            self.assertEqual(restored.max_additions,quota)
            self.assertEqual(m.update(flat(2)),restored.update(flat(2)))
            self.assertEqual(m.fingerprint,restored.fingerprint)
            self.assertEqual(SeedMap().max_additions,48)

    def test_paired_results(self):
        baseline = json.loads((ROOT/"results/s1/hires.json").read_text())["clips"]
        records = json.loads((ROOT/"results/s1/density.json").read_text())["clips"]
        self.assertEqual(set(baseline),set(records))
        for name,scene in records.items():
            self.assertEqual(scene["inputs"],baseline[name]["inputs"])
            for key,b in scene["budgets"].items():
                self.assertEqual(b["points"],sum(e["added"] for e in b["events"]))
                self.assertTrue(all(e["added"]==min(int(key),e["candidates"]) for e in b["events"][1:]))
                self.assertEqual(b["prefix"]["views"][-1]["counts"],b["final"]["views"][-1]["counts"])
                for stage in ("prefix","final"):
                    for cm,table in b[stage]["from48"].items():
                        np.testing.assert_array_equal(np.sum(table,0),b[stage]["counts"][cm])
                        np.testing.assert_array_equal(np.sum(table,1),baseline[name][stage]["counts"][cm])
                        np.testing.assert_array_equal(table,np.sum([v["from48"][cm] for v in b[stage]["views"]],0))


if __name__=="__main__":
    unittest.main()
