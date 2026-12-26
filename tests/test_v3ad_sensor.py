"""Standalone RGB-D integration tests. Inputs intentionally omit reference trajectories."""
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None

APP = os.getenv("SG_TRACK_BIN")


@unittest.skipUnless(APP and cv2 is not None, "set SG_TRACK_BIN for native RGB-D tests")
class Registration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root/"source"
        self.data = np.random.default_rng(501).integers(0,255,(480,640,3),dtype=np.uint8)

    def build(self,shift=0,blank=False):
        for path in ("rgb","depth"):
            (self.source/path).mkdir(exist_ok=True,parents=True)
            with (self.source/(path+".txt")).open("w",encoding="utf8") as f:
                for i in range(49):
                    t = 1200.+i/30.+(path=="depth")*.002
                    f.write(f"{t:.9f} {path}/{i}.png\n")
                    if i%8:
                        continue
                    if path=="rgb":
                        image = np.roll(self.data,-shift*(i//8),axis=1)
                        if blank and i==24:
                            image[:] = 0
                    else:
                        image = np.full((480,640),10000,dtype="u2")
                    self.assertTrue(cv2.imwrite(str(self.source/path/(str(i)+".png")),image))
        self.assertFalse((self.source/"groundtruth.txt").exists())
        self.assertFalse((self.source/"rgb/39.png").exists())

    def run_track(self,label,threads=2):
        dest = self.root/label
        proc = subprocess.run([APP,"--input",self.source,"--out",dest,"--threads",str(threads),
                          "--features","384"],capture_output=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        with (dest/"registration.csv").open(encoding="utf8") as f:
            tracks = list(csv.DictReader(f))
        return json.loads(proc.stdout),tracks

    def test_stationary_without_queries_or_ground_truth(self):
        self.build()
        h,rows = self.run_track("first")
        self.assertEqual(int(h["writes"]),7)
        self.assertEqual([int(r["index"]) for r in rows],list(range(0,49,8)))
        self.assertTrue(all(abs(float(r["px"]))<1.e-6 for r in rows))
        self.assertTrue(np.array_equal(self.data[1::4,1::4],cv2.imread(str(self.root/"first/mav0/rgb0/data/000000.png"))))
        old = (self.root/"first/registration.csv").read_bytes()
        p = subprocess.run([APP,"--input",self.source,"--out",self.root/"first"],capture_output=True)
        self.assertNotEqual(p.returncode,0)
        self.assertEqual((self.root/"first/registration.csv").read_bytes(),old)

    def test_metric_direction_and_thread_consistency(self):
        self.build(shift=5)
        _,r = self.run_track("worker1",1)
        _,v = self.run_track("worker3",3)
        self.assertEqual(r,v)
        self.assertAlmostEqual(float(r[-1]["px"]),.1142857143,delta=.012)
        self.assertLess(abs(float(r[-1]["py"])),.01)

    def test_disconnected_image_is_missing(self):
        self.build(blank=True)
        h,r = self.run_track("absent")
        self.assertEqual(int(h["writes"]),6)
        self.assertEqual(r[3]["located"],"0")
        self.assertEqual(r[3]["px"],"")
        self.assertFalse((self.root/"absent/mav0/rgb0/data/000024.png").exists())

    def test_path_traversal_is_not_a_camera(self):
        self.build()
        f = self.source/"rgb.txt"
        f.write_text(f.read_text().replace("rgb/8.png","../8.png"),encoding="utf-8")
        proc = subprocess.run([APP,"--input",self.source,"--out",self.root/"absent"],capture_output=True)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn(b"unsafe input path",proc.stderr)
        self.assertFalse((self.root/"absent").exists())
