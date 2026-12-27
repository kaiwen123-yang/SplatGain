import unittest
import numpy as np
try:
    from splatgain.v3bg_scene import Scene,ALL,SOURCES,sensor,trajectory,intrinsics,observe,probes,section
except ImportError:
    ALL=None


@unittest.skipUnless(ALL,"requires SciPy")
class Sweep(unittest.TestCase):
    def test_no_clock_overlap_and_resolution(self):
        self.assertEqual(len(ALL),252)
        a=np.stack([trajectory(j,False) for j in range(36)])
        b=np.stack([trajectory(j,True) for j in range(6)])
        self.assertGreater(np.linalg.norm(a[None]-b[:,None],axis=(2,3)).min(),.001)
        low,high=intrinsics(False),intrinsics(True)
        x=np.array([.13,.247,1.])
        np.testing.assert_allclose((low@x)[:2]*4.+1.5,(high@x)[:2])

    def test_same_measurements_in_camera_ablation(self):
        a,b=[sensor(Scene(31,49,26,1250,c)) for c in SOURCES[1:]]
        for i in range(3):
            np.testing.assert_array_equal(a[i],b[i])
        np.testing.assert_array_equal(a[3][0],b[3][0])
        self.assertGreater(np.linalg.norm(a[3]-b[3]),.001)

    def test_oblique_reference(self):
        for t in (Scene(8,49,26,2150,"jitter"),Scene(53,90,26,1250,"rough"),Scene(0,0,0,1250,"sensor")):
            T=trajectory(3,True)
            c,d,thin=observe(t,T,True)
            marks=probes(t,T,thin)
            p=section(d,d,marks)
            self.assertEqual(p["three"],p["resolvable"])
            self.assertEqual(bool(thin.any()),bool(t.width_mm))
            if t.width_mm:
                self.assertGreater(p["resolvable"],30)
                self.assertEqual(section(np.zeros_like(d),d,marks)["three"],0)
