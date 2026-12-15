from pathlib import Path
from hashlib import sha256
import json
import unittest
import numpy as np
try:
    import cv2
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]/"results/s4"


class Streams(unittest.TestCase):
    @unittest.skipUnless(torch is not None,"needs PyTorch and OpenCV")
    def test_release_times(self):
        from experiments.s4_deadline import latest
        self.assertEqual(latest([55,40,210,45,55,50],100),[1,5])
        self.assertEqual(latest([400,10,10,200,10,10],100),[-1,2])
        self.assertEqual(latest([100]*6,100),[2,5])
        self.assertEqual(latest([10,10,10,10,10,120],100),[2,4])
        with self.assertRaises(ValueError):
            latest([10,-1,3],100)

    def test_frozen_arms_and_coverage(self):
        results = json.loads((ROOT/"deadline.json").read_bytes())["clips"]
        count = 0
        for n,summary in results.items():
            ctrl = None
            for folder,total in (("timing",6),("replicas",11),("split",7)):
                raw = (ROOT/f"{folder}/{n}.json").read_bytes()
                doc = json.loads(raw)
                self.assertNotIn(n,doc["train"])
                arms = doc["arms"]
                self.assertEqual(len(arms),total)
                if ctrl is None:
                    ctrl = arms["keep"]
                    count += len(ctrl["states"])
                for label,log in arms.items():
                    self.assertEqual(log["centres"],ctrl["centres"])
                    self.assertEqual(log["arrival"]["per_view"][-1],log["final"]["per_view"][-1])
                    for c in ("arrival","final"):
                        for t in ("10","5"):
                            m = np.array(log[c]["paired"][t])
                            np.testing.assert_array_equal(m.sum(1),ctrl[c]["counts"][t])
                            np.testing.assert_array_equal(m.sum(0),log[c]["counts"][t])
                if folder!="timing":
                    self.assertFalse(doc["timing"])
                    continue
                self.assertEqual(summary["source"],sha256(raw).hexdigest())
                self.assertEqual(doc["orders"][0],doc["orders"][1][::-1])
                for label,series in summary["arms"].items():
                    for j,measure in enumerate(series):
                        for period in ("100","150"):
                            v = measure[period]
                            self.assertEqual(np.sum(v["per_view"],0).tolist(),v["correct"])
                            completed = doc["timing"][label][j][period]["ready"]
                            self.assertEqual(completed,[(f+1)//3-1 for f in v["latest"]])
                            for i,r in enumerate(v["latest"]):
                                self.assertTrue(-1<=r<=3*i+2)
                                if r<0:
                                    self.assertEqual(v["per_view"][i],[0,0])
                                elif r==3*i+2:
                                    self.assertEqual(v["per_view"][i],arms[label]["arrival"]["per_view"][i][1:3])
        self.assertEqual(count,38)
