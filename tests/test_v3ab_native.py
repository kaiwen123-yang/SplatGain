import unittest
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import subprocess
import csv
import json
import numpy as np
from splatgain.v3x_compact import unpack

APP = os.getenv("SG_NATIVE_BIN")
try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipUnless(APP and cv2 is not None and sys.platform.startswith("linux"),
                     "set SG_NATIVE_BIN to the compiled native mapper on the CUDA test machine")
class NativeTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.work = Path(self.folder.name)
        self.d = self.work/"in"
        self.file = self.work/"map.sg16"
        h = hashlib.sha256()
        images = []
        for i in (0,8,16):
            c = np.empty((120,160,3),"u1")
            c[:] = [64,128,192]
            z = np.full((120,160),7500,dtype="u2")
            h.update(c.tobytes()+z.astype("<u2").tobytes())
            images.append((str(1000000000+i*10000000),f"{i:06d}.png",c,z))
        for key in ("rgb0","depth0"):
            out = self.d/key/"data"
            out.mkdir(parents=True)
            with (out.parent/"data.csv").open("w",newline="") as f:
                w = csv.writer(f)
                w.writerow(["#timestamp [ns]","filename"])
                for t,n,c,z in images:
                    w.writerow([t,n])
                    self.assertTrue(cv2.imwrite(str(out/n),c[:,:,::-1] if key=="rgb0" else z))
        with (self.d/"gt_trajectory.csv").open("w",newline="") as f:
            w = csv.writer(f)
            w.writerow("timestamp px py pz qx qy qz qw".split())
            for t,_,_,_ in images:
                w.writerow([t,0,0,0,0,0,0,1])
        self.expected = h.hexdigest()

    def command(self,*extra,accept=True):
        run = subprocess.run([APP,"--input",self.d,"--out",self.file,*extra],
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        if not accept:
            self.assertNotEqual(run.returncode,0)
            return None
        self.assertEqual(run.returncode,0,run.stderr)
        return json.loads(run.stdout)

    def test_raw_map_and_no_overwrite(self):
        r = self.command("--steps","0")
        self.assertEqual(r["sensor"],self.expected)
        self.assertEqual(r["points"],3600)
        data = self.file.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),r["map_id"])
        g = unpack(data)
        self.assertEqual(g.shape,(3600,14))
        np.testing.assert_allclose(g[:,2],1.5,atol=1.e-5)
        np.testing.assert_allclose(g[:,11:],np.broadcast_to(np.array([64.,128.,192.])/255.,(3600,3)),atol=1.e-5)
        self.command(accept=False)
        self.assertEqual(self.file.read_bytes(),data)

    def test_odd_sampling_and_color(self):
        r = self.command("--stride","3","--steps","3")
        g = unpack(self.file.read_bytes())
        self.assertEqual(len(g),r["points"])
        self.assertGreater(len(g),6000)
        self.assertTrue(np.isfinite(g).all())
        self.assertEqual(r["writes"],3)

    def test_bad_clock(self):
        path = self.d/"depth0/data.csv"
        path.write_text(path.read_text().replace("000008","000010"))
        self.command(accept=False)
        self.assertFalse(self.file.exists())

    def test_reject_invalid_camera(self):
        path = self.d/"gt_trajectory.csv"
        path.write_text(path.read_text().replace(",1\n",",2\n"))
        self.command(accept=False)
        self.assertFalse(self.file.exists())

    def test_wrong_depth_format_and_unsupported_options(self):
        self.command("--steps","9",accept=False)
        self.command("--stride","0",accept=False)
        self.command("--intrinsics","nan,1,1,1",accept=False)
        cv2.imwrite(str(self.d/"depth0/data/000008.png"),np.ones((120,160),dtype="u1"))
        self.command(accept=False)
        self.assertFalse(self.file.exists())
