import unittest
from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from experiments import s9_factorial as trial
from experiments.s8_reassociate import apply_plan
from splatgain.real.sequence import Frame
from splatgain.window import Choice


class FactorialTests(unittest.TestCase):
    def test_menu_and_pose_lock(self):
        self.assertEqual(len(trial.ARMS), 25)
        names = {a.name for a in trial.ARMS}
        self.assertEqual(len(names), 25)
        self.assertTrue(set(trial.S8).issubset(names))
        pose = Choice(np.array([.2, 0., 0., .1, 0., 0., 0., 0.]), 0, 4.)
        for name, bits in (("pose_off", 0), ("pose_on", 3)):
            fit, action = trial.Arm(name).select({"pose":pose})
            self.assertIs(fit, pose)
            self.assertEqual(action, bits)
            with self.assertRaises(ValueError):
                trial.Arm(name).select({"pose":replace(pose, action=1)})

    @unittest.skipUnless(find_spec("torch"), "requires SeedMap")
    def test_exact_s8_writes_with_and_without_refresh(self):
        from splatgain.seedmap import SeedMap
        k = np.array([[96.,0.,79.5], [0.,96.,59.5], [0.,0.,1.]])
        y, x = np.indices((120, 160))
        z = (1.+.25*(x>=70)+.001*y).astype(np.float32)
        now = Frame("2", 1., k, np.eye(4), np.zeros((120,160,3), np.float32), z)
        old = replace(now, uid="1", time=0., depth=z.copy())
        old.depth[:, 65:75] = 0.
        mapper = SeedMap(max_additions=3072)
        mapper.update(old)
        before = mapper.fingerprint
        plan = trial.freeze(mapper, now)
        for refresh in (False, True):
            for action in range(4):
                fit = Choice(np.array([.4,0.,.1,.3,0.,0.,.2,-.3]), action, 0.)
                ref, T, stats = apply_plan(mapper, now, plan, fit, refresh)
                model, writer, row = trial.materialize(mapper, now, plan, fit.x, action, refresh)
                self.assertEqual(model.fingerprint, ref.fingerprint)
                self.assertEqual(stats, (row["initial"], row["actual"], row["common"]))
                self.assertEqual(row["actual"], row["added0"]+row["added1"]+row["outside"])
                self.assertEqual(row["executed"] & ~action, 0)
                np.testing.assert_array_equal(T, writer)
        self.assertEqual(mapper.fingerprint, before)

    @unittest.skipUnless(find_spec("cv2") and find_spec("torch"), "requires RGBDStream")
    def test_handoff_only_changes_future_prefix(self):
        from splatgain.stream import SensorFrame
        rng = np.random.default_rng(404)
        rgb = rng.uniform(.1, .9, (480,640,3)).astype(np.float32)
        K = np.array([[525.,0.,319.5], [0.,525.,239.5], [0.,0.,1.]])
        z = np.ones((480,640), np.float32)
        items = [SensorFrame(str(i), i/30, K, rgb, z) for i in range(6)]

        def known_shift(before, view, *args):
            from types import SimpleNamespace
            surface, match, birth, labels, _ = trial.freeze(before, view)
            w = SimpleNamespace(surface=surface, match=match, new=birth, labels=labels)
            pose = Choice(np.array([1.,0.,0.,0.,0.,0.,0.,0.]), 0, 0.)
            return w, {"pose":pose}, {"evaluations":0}

        trial.setup()
        with patch.object(trial, "make", known_shift):
            a, b = [trial.replay(items, trial.Arm("pose_on", False, p), None)
                    for p in (False, True)]
        self.assertEqual(a[0][0].fingerprint, b[0][0].fingerprint)
        np.testing.assert_array_equal(a[0][1], b[0][1])
        np.testing.assert_array_equal(b[0][1], b[0][2])
        self.assertAlmostEqual(b[0][2][0,3]-a[0][2][0,3], .01)
        self.assertNotEqual(a[1][3]["raw_pose"], b[1][3]["raw_pose"])
        self.assertEqual(a[0][3]["requested"], 3)
        self.assertEqual(a[0][3]["executed"], 0)
