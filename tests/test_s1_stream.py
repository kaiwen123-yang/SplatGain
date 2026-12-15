"""Sensor-only stream boundaries, recovery and continuation."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
try:
    import torch
    import cv2
except ImportError:
    cv2 = None
if cv2 is not None:
    from splatgain.stream import RGBDStream, SensorFrame, read_frames, render_current


@unittest.skipUnless(cv2 is not None, "needs OpenCV and PyTorch")
class StreamChecks(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[210.,0.,159.5],[0.,210.,119.5],[0.,0.,1.]])
        gray = np.random.default_rng(2407).random((240,320),dtype=np.float32)
        y,x = np.indices(gray.shape)
        z = (1.5+.2*np.sin(x/60.)+.1*np.sin(y/50.)).astype(np.float32)
        self.f = SensorFrame("0",0.,self.K,np.repeat(gray[...,None],3,axis=2),z)

    def test_reader_does_not_require_or_accept_pose_or_ground_truth(self):
        row = dict(id="A",timestamp=1.,K=self.K.tolist(),rgb="a.npy",depth="b.npy",depth_scale=1000.)
        with TemporaryDirectory() as tmp:
            np.save(Path(tmp)/"a.npy",np.zeros((16,16,3),np.uint8))
            np.save(Path(tmp)/"b.npy",np.full((16,16),2500,np.uint16))
            records = read_frames([json.dumps(row),"malformed next record"], tmp)
            f = next(records)
            np.testing.assert_array_equal(f.depth,2.5)
            self.assertFalse(hasattr(f,"pose"))
            for key in ("T_wc","reference","mask","role"):
                with self.assertRaises(ValueError):
                    next(read_frames([json.dumps({**row,key:None})],tmp))

    def test_rejections_never_write_or_replace_last_reference(self):
        s = RGBDStream()
        self.assertEqual(s.push(self.f)["status"],"origin")
        frozen = s.mapper.fingerprint
        ref = s.tracker.reference
        for i,fields in enumerate((dict(depth=None),dict(rgb=None),dict(rgb=None,depth=None),
                                   dict(rgb=self.f.rgb*0.),dict(depth=self.f.depth*0.)),1):
            f = replace(self.f,time=float(i),**fields)
            self.assertFalse(s.push(f)["committed"])
            self.assertEqual(frozen,s.mapper.fingerprint)
            self.assertIs(ref,s.tracker.reference)
        with self.assertRaises(ValueError):
            s.push(self.f)
        self.assertEqual(s.gap,5)

    def test_resume_in_gap(self):
        s = RGBDStream()
        s.push(self.f)
        s.push(replace(self.f,uid="1",time=1.,rgb=None))
        with TemporaryDirectory() as tmp:
            s.save(Path(tmp)/"run")
            other = RGBDStream.load(Path(tmp)/"run")
            self.assertEqual(other.gap,1)
            self.assertEqual(other.time,1.)
            nxt = replace(self.f,uid="2",time=2.)
            a,b = s.push(nxt),other.push(nxt)
            self.assertTrue(a["committed"])
            self.assertEqual(a,b)
            self.assertEqual(s.mapper.fingerprint,other.mapper.fingerprint)

    def test_lattice_checkpoint_and_stale_camera(self):
        s = RGBDStream(stride=4,max_additions=3072)
        s.push(self.f)
        self.assertEqual(len(s.mapper.counts),80*60)
        with TemporaryDirectory() as tmp:
            s.save(Path(tmp)/"run")
            loaded = RGBDStream.load(Path(tmp)/"run")
            self.assertEqual((loaded.stride,loaded.mapper.max_additions),(4,3072))
            f = replace(self.f,time=1.)
            with self.assertRaises(ValueError):
                render_current(loaded,f,None)
            self.assertEqual(s.push(f),loaded.push(f))
            self.assertEqual(s.mapper.fingerprint,loaded.mapper.fingerprint)
        for stride in (0,17,1.5):
            with self.assertRaises(ValueError):
                RGBDStream(stride=stride)

    def test_real_outcomes(self):
        d = json.loads((ROOT/"results/s1/stream.json").read_text(encoding="utf8"))
        old = json.loads((ROOT/"results/s1/tracking.json").read_text(encoding="utf8"))
        for name,clip in d["clips"].items():
            n = clip["sensor_count"]
            for label in ("clean","resumed"):
                r = clip["runs"][label]
                self.assertEqual(r["commits"], n)
                self.assertEqual(r["map_hashes"],old["clips"][name]["map_hashes"]["joint"])
                self.assertEqual(r["trajectory_hash"],old["clips"][name]["trajectory_hash"]["joint"])
            for r in clip["runs"].values():
                self.assertEqual(sum(r["counts"].values()),n)
                self.assertLessEqual(r["commits"],n-r["gap"])
                self.assertEqual(sum(r["counts"].get(k,0) for k in ("origin","accepted","wide")),r["commits"])


class PipelineTests(unittest.TestCase):
    def test_receipts(self):
        a,b = json.loads((ROOT/"results/s1/pipeline.json").read_text())["runs"]
        self.assertEqual(list(a),list(b)[::-1])
        self.assertEqual(sum(r["accepted"] for r in a.values()),96)
        for k in a:
            self.assertEqual(a[k]["final_hash"],b[k]["final_hash"])
            for r in (a[k],b[k]):
                times = [e["ms"] for e in r["events"]]
                self.assertAlmostEqual(r["total_ms"],sum(times))
                self.assertAlmostEqual(r["p95"],np.percentile(times,95))
                self.assertTrue(all(e["ms"]>=e["track_map_ms"]+e["decode_ms"]+e["render_ms"]
                                    for e in r["events"]))
            for p,q in zip(a[k]["events"],b[k]["events"],strict=True):
                for key in ("uid","status","points","pose_hash","image_hash"):
                    self.assertEqual(p[key],q[key])


if __name__ == "__main__":
    unittest.main()
