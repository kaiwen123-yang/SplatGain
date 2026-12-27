from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
try:
    import cv2
    import scipy
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, "requires OpenCV and SciPy")
class RegisteredPair(unittest.TestCase):
    def setUp(self):
        from splatgain.v3aq_input import ingest
        self.read = ingest
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.listing = "#timestamp [ns],filename\n10,000000.png\n18,000008.png\n"
        self.pose = "timestamp,px,py,pz,qx,qy,qz,qw\n10,0,0,0,0,0,0,1\n18,.1,0,0,0,0,0,1\n"
        self.track = self.root/"gt_trajectory.csv"
        self.track.write_text(self.pose)
        self.rgb = np.zeros((120,160,3),np.uint8)
        self.rgb[:,:,:] = (9,31,97)
        self.z = np.full((120,160), 8001, np.uint16)
        for name, image in (("rgb0", self.rgb), ("depth0", self.z)):
            (self.root/name/"data").mkdir(parents=True)
            (self.root/name/"data.csv").write_text(self.listing)
            for i in (0,8):
                self.assertTrue(cv2.imwrite(str(self.root/name/"data"/f"{i:06}.png"),image))

    def test_rgb_and_metric_input(self):
        (z,c,t,k), m = self.read(self.root)
        self.assertEqual(sha256((self.rgb[:,:,::-1].tobytes()+self.z.astype("<u2").tobytes())*2).hexdigest(),
                         m["sensor"])
        self.assertEqual((int(z[0,0,0]),tuple(c[1,0,0]),t[1,0,3]),(8001,(97,31,9),.1))
        self.assertEqual(m["writes"],2)
        self.assertEqual(k[0,0],131.25)

    def test_alignment_and_pose_rejections(self):
        for token in ("18,nan,0,0,0,0,0,1", "19,.1,0,0,0,0,0,1", "18,.1,0,0,0,0,0,0"):
            self.track.write_text(self.pose.replace("18,.1,0,0,0,0,0,1",token))
            with self.assertRaises(ValueError):
                self.read(self.root)
        self.track.write_text(self.pose.split("18,")[0])
        with self.assertRaises(ValueError):
            self.read(self.root)

    def test_excludes_queries_and_non_metric_depth(self):
        self.assertTrue(cv2.imwrite(str(self.root/"depth0/data/000008.png"),self.z.astype("u1")))
        with self.assertRaises(ValueError):
            self.read(self.root)
        for name in ("rgb0","depth0"):
            (self.root/name/"data.csv").write_text(self.listing.replace("000008","000004"))
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.read(self.root)
