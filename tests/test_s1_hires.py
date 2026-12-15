"""Full resolution sensor quantization and independent aggregation checks."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.s1_hires import evaluate, summarize
from splatgain.real.sequence import Frame, digest
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from experiments.s1_hires_input import prepare


class HighResolutionChecks(unittest.TestCase):
    @unittest.skipUnless(torch is not None,"requires SeedMap")
    def test_input_range_units_and_anchor(self):
        depth = np.array([[.11999,.12,.7057,8.,8.001,0.]],np.float32)
        pose = np.eye(4)
        pose[:3,3] = [3.,5.,2.]
        f = Frame("1",.1,np.eye(3),pose,np.ones((1,6,3),np.float32)*.5,depth)
        v,key = prepare(f,np.array([1.,1.,1.]),.25)
        raw = np.array([[0,120,706,8000,0,0]],np.uint16)
        np.testing.assert_array_equal(v.depth,raw.astype(np.float32)/1000.)
        np.testing.assert_array_equal(v.pose[:3,3],[1.5,2.,1.25])
        np.testing.assert_array_equal(f.pose[:3,3],[3.,5.,2.])
        self.assertEqual(key,digest(np.full((1,6,3),128,np.uint8),raw,v.K,v.pose))

    def test_misses_and_pooled_color(self):
        frame = Frame("a",0.,np.eye(3),np.eye(4),np.ones((1,5,3)),np.array([[1.,1.,1.,1.,0.]]))
        image = np.zeros((1,5,6))
        image[0,:,5] = [.8,1.08,1.2,0.,0.]
        stats = dict(total_ms=1.,device_bytes=0)
        a,_ = evaluate(frame,image,stats,4)
        image[...,:3] = 1.
        b,_ = evaluate(frame,image,stats,4)
        result = summarize([a,b])
        self.assertEqual(result["counts"],{"10":[2,2,2,2],"5":[2,0,4,2]})
        self.assertAlmostEqual(result["psnr_db"],10*np.log10(2.))

    def test_real_frozen_prefixes(self):
        data = json.loads((ROOT/"results/s1/hires.json").read_text())
        self.assertEqual(sum(len(c["inputs"]) for c in data["clips"].values()),96)
        for c in data["clips"].values():
            self.assertEqual(c["points"],sum(e["added"] for e in c["events"]))
            for side,axis in (("prefix",1),("final",0)):
                reconstructed = summarize(c[side]["views"])
                self.assertEqual(c[side]["counts"],reconstructed["counts"])
                self.assertAlmostEqual(c[side]["psnr_db"],reconstructed["psnr_db"])
                for cm,matrix in c["prefix_to_final"].items():
                    np.testing.assert_array_equal(np.sum(matrix,axis),c[side]["counts"][cm])
            self.assertEqual(c["prefix"]["views"][-1]["counts"],c["final"]["views"][-1]["counts"])


if __name__=="__main__":
    unittest.main()
