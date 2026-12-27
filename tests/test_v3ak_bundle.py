"""Independent metric projection and synthetic shift tests for the native bundle."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import os
import subprocess
import unittest

import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None and os.getenv("SG_BUNDLE_BIN"), "requires native camera refit")
class Bundle(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw, self.mav = self.root/"raw", self.root/"given"
        self.idx = list(range(0, 41, 8))
        grey = np.random.default_rng(131).integers(0, 255, (480, 640), dtype="u1")
        for kind in ("rgb", "depth"):
            d = self.raw/kind
            d.mkdir(parents=True)
            text = []
            for i in range(41):
                filename = f"{i:06}.png"
                text.append(f"{1.+i*.025:.4f} {kind}/{filename}")
                # The query and all unscheduled observations deliberately have no payload.
                if i in self.idx:
                    arr = (np.roll(grey, -4*(i//8), axis=1) if kind == "rgb"
                           else np.full_like(grey, 10000, dtype="u2"))
                    self.assertTrue(cv2.imwrite(str(d/filename), arr))
            (self.raw/f"{kind}.txt").write_text("\n".join(text))
            target = self.mav/(kind+"0")
            target.mkdir(parents=True)
            with (target/"data.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["#timestamp [ns]", "filename"])
                for i in self.idx:
                    w.writerow([1000000000+i*25000000, f"{i:06}.png"])
        with (self.mav/"gt_trajectory.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow("timestamp px py pz qx qy qz qw".split())
            for i in self.idx:
                w.writerow([1000000000+i*25000000, i/525.+(.007 if i else 0.),
                            -.004 if i else 0., .01 if i else 0., 0., 0., 0., 1.])
        self.cmd = [os.environ["SG_BUNDLE_BIN"], self.raw, self.mav]

    def test_depth_and_pose_recovery_exact_inputs(self):
        for threads in (1, 3):
            dest = self.root/f"r{threads}"
            cmd = [*self.cmd, dest, str(threads), "120", "panel"]
            log = [json.loads(l) for l in subprocess.check_output(cmd, text=True).splitlines()]
            self.assertEqual([r["arm"] for r in log], ["fixed", "individual", "shared", "weak"])
            self.assertEqual(len({r["incidences"] for r in log}), 1)
            self.assertGreater(log[0]["multi"], 420)
            for row in log:
                p = dest/(row["arm"]+".csv")
                values = np.loadtxt(p, delimiter=",", skiprows=1)
                np.testing.assert_allclose(values[0, 1:], [0., 0., 0., 0., 0., 0., 1.], atol=1.e-9)
                np.testing.assert_allclose(values[:, 1], np.array(self.idx)/525., atol=.0015)
                self.assertLess(np.abs(values[:, 2:4]).max(), .0015)
                if threads == 3:
                    self.assertEqual(p.read_bytes(), (self.root/"r1"/p.name).read_bytes())
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

    def test_reject_query_on_write_clock(self):
        for sub in ("rgb0", "depth0"):
            f = self.mav/sub/"data.csv"
            f.write_text(f.read_text().replace("000040.png", "000039.png"))
        output = subprocess.run([*self.cmd, self.root/"invalid", "1", "120", "shared"],
                                capture_output=True, text=True)
        self.assertNotEqual(output.returncode, 0)
        self.assertIn("query leakage", output.stderr)
        self.assertFalse((self.root/"invalid").exists())


@unittest.skipUnless(os.getenv("SG_BUNDLE_PROBE"), "requires joint normal probe")
class Elimination(unittest.TestCase):
    def test_native_camera_system_against_direct_schur(self):
        # Two independent observations of one source depth. Different target depths.
        observed = np.loadtxt(subprocess.check_output([os.environ["SG_BUNDLE_PROBE"]]).splitlines())
        self.assertEqual(observed.shape, (18, 19))
        from scipy.spatial.transform import Rotation
        P = np.array([[0., 0., 0.], [.12, .03, .01], [-.11, .006, .015]])
        unit = np.array([.12, -.25, 1.])
        sigma = .008+.0025*2.**2
        def residual(x):
            rot = Rotation.from_rotvec(x[:18].reshape(-1, 6)[:, 3:]).as_matrix()
            T = np.einsum("nij,nj->ni", rot, P) + x[:18].reshape(-1, 6)[:, :3]
            pt = T[0] + rot[0] @ unit * (2. + x[-1])
            q = np.einsum("nji,nj->ni", rot[1:], pt-T[1:])
            uv = 525.*q[:, :2]/q[:, 2:]+np.array([319.5, 239.5])
            d = np.array([1.996, 1.982])
            e = np.column_stack((uv-np.array([[352., 97.], [412., 106.]]),
                                 (q[:, 2]-d)/(.008+.0025*d*d)))
            return np.r_[e.ravel(), x[-1]/sigma]
        r = residual(np.zeros(19))
        J = np.stack([(residual(step)-residual(-step))/2.e-6 for step in np.eye(19)*1.e-6], axis=1)
        w = np.array([.72, .38])/(1.+(r[:6].reshape(2, 3)**2).sum(1)/4.)
        H = J.T*np.r_[np.repeat(w, 3), 1.]
        right = H@r
        G = H@J
        expected = np.column_stack((G[:18, :18], right[:18]))-np.outer(
            G[:18, -1], np.r_[G[-1, :18], right[-1]])/G[-1, -1]
        np.testing.assert_allclose(observed, expected, atol=5.e-5, rtol=3.e-7)
