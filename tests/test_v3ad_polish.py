"""A known planar RGB-D displacement with identical imagery and a biased supplied pose."""
from pathlib import Path
import csv
import tempfile
import unittest
import os
import subprocess

import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None

BIN = os.getenv("SG_POLISH_BIN")


@unittest.skipUnless(BIN and cv2 is not None, "set SG_POLISH_BIN for the compiled registration tests")
class CameraUpdate(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)
        rgb = np.random.default_rng(2307).integers(0,255,(120,160,3),dtype="u1")
        z = np.full((120,160),11000,dtype="u2")
        self.names = []
        for k,data in (("depth0",z),("rgb0",rgb)):
            dest = self.path/k
            (dest/"data").mkdir(parents=True)
            with (dest/"data.csv").open("w") as f:
                f.write("#timestamp [ns],filename\n")
                for i in range(5):
                    name = f"{8*i:06d}.png"
                    self.assertTrue(cv2.imwrite(str(dest/"data"/name),data))
                    f.write(f"{i+1},{name}\n")
        self.p = self.path/"gt_trajectory.csv"
        rows = ["timestamp,px,py,pz,qx,qy,qz,qw"]
        for i in range(5):
            rows.append(f"{i+1},0,0,{i*.006},0,0,0,1")
        self.p.write_text("\n".join(rows)+"\n")

    def test_pose_contracts_and_anchor_fixed(self):
        for mode in ("mixed","plane","local"):
            p = self.path/(mode+".csv")
            args = [BIN,self.path,p,mode,"1","2"]
            subprocess.check_output(args)
            with p.open() as f:
                poses = list(csv.DictReader(f))
            self.assertEqual(float(poses[0]["pz"]),0.)
            self.assertLess(max(abs(float(q["pz"])) for q in poses),.002)
            self.assertNotEqual(subprocess.run(args,capture_output=True).returncode,0)

    def test_swapped_index_rejected(self):
        self.p.write_text(self.p.read_text().replace("3,0,0,0.012","7,0,0,0.012"))
        cmd = [BIN,self.path,self.path/"x.csv","plane","1","1"]
        self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
