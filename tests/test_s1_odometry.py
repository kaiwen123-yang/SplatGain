from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"experiments")]
try:
    import cv2
except ImportError:
    cv2 = None
try:
    import torch
except ImportError:
    torch = None
if cv2 is not None:
    from splatgain.odometry import Observation, Tracker, register, xyz, project
    if torch is not None:
        from s1_track_scale import scale_test, scale_about_first
        from s1_track import estimate
        from splatgain.real.sequence import Frame


@unittest.skipUnless(cv2 is not None, "requires OpenCV")
class OdometryTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[220.,0,160],[0,220.,120],[0,0,1.]])
        self.rgb = np.random.default_rng(7).random((240,320,3),dtype=np.float32)
        self.z = np.full((240,320),2.,np.float32)
        self.a = Observation.from_rgbd(1.,self.k,self.rgb,self.z)
        self.b = Observation.from_rgbd(2.,self.k,np.roll(self.rgb,3,axis=1),self.z)

    def test_roundtrip(self):
        uv = np.array([[10,180],[100,60],[200,0]])
        np.testing.assert_allclose(project(xyz(uv,np.array([1,2,3]),self.k),self.k),uv)

    def test_motion_direction(self):
        for dense in (False,True):
            T, diag = register(self.a, self.b, dense)
            self.assertEqual(diag["status"],"accepted")
            np.testing.assert_allclose(T[:3,3],[6/220,0,0],atol=.002)
            np.testing.assert_allclose(T[:3,:3],np.eye(3),atol=.002)
            self.assertEqual(diag["dense"]>0,dense)

    def test_rejection_does_not_write(self):
        track = Tracker()
        self.assertIsNone(track.push(replace(self.a,time=0.,z=np.zeros_like(self.z)))[0])
        np.testing.assert_array_equal(track.push(self.a)[0],np.eye(4))
        self.assertIsNone(track.push(replace(self.a,time=1.5,gray=self.a.gray*0))[0])
        self.assertIs(track.reference,self.a)
        p,_ = track.push(self.b)
        self.assertAlmostEqual(p[0,3],-6/220,delta=.002)
        with self.assertRaises(ValueError):
            track.push(self.b)

    @unittest.skipUnless(torch is not None,"requires map evaluator")
    def test_given_poses_are_ignored(self):
        frames = [Frame("a",1.,self.k,np.eye(4),self.rgb,self.z),
                  Frame("b",2.,self.k,np.eye(4),np.roll(self.rgb,3,axis=1),self.z)]
        p,_ = estimate(frames,True)
        q,_ = estimate([replace(f,pose=np.full((4,4),np.nan)) for f in frames],True)
        np.testing.assert_array_equal(p,q)

    @unittest.skipUnless(torch is not None,"requires map evaluator")
    def test_translation_scale(self):
        poses = [np.eye(4) for _ in range(6)]
        for j,p in enumerate(poses):
            p[0,3] = j+3
        a = scale_about_first(poses,.256)
        self.assertEqual(a[0][0,3],3.)
        self.assertEqual(poses[1][0,3],4.)
        s = scale_test(a,poses)
        self.assertAlmostEqual(s["slope"],.256)
        self.assertAlmostEqual(s["median_mm"]["0.256"],0.)
        with self.assertRaises(ValueError):
            scale_about_first(poses,0.)


class Readback(unittest.TestCase):
    def test_support_and_counts(self):
        for filename in ("tracking","tracking_scale"):
            r = json.loads((ROOT/f"results/s1/{filename}.json").read_text())
            for name,d in r["clips"].items():
                self.assertEqual(len(d["queries"]),dict(bonn=8,desk=12,hall=6,kitchen=6)[name])
                for key,s in d["summary"].items():
                    table = np.sum([q["depths"][key]["10"] for q in d["queries"]],axis=0)
                    np.testing.assert_array_equal(s["counts"],table.sum(0))
                    self.assertEqual(s["net"],table[:,1].sum()-table[1].sum())
                    self.assertEqual(s["valid"],table.sum())
                    self.assertAlmostEqual(s["correct_pct"],100*table[:,1].sum()/table.sum())
