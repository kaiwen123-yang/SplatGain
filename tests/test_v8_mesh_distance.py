import shutil
import subprocess
import tempfile
from pathlib import Path
import unittest

import numpy as np
from splatgain.v8_mesh_distance import kernel,distance,probes


@unittest.skipUnless(shutil.which("g++"),"requires native compiler")
class TriangleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        src=Path(__file__).resolve().parents[1]/"src/splatgain/native/v8_mesh_distance.cpp"
        out=Path(cls.dir.name)/"points.so"
        subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-shared","-fopenmp","-fPIC",
                       str(src),"-o",str(out)],check=True)
        cls.fn=kernel(out)

    def test_face_edges_and_vertex(self):
        p=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
        q=np.array([[.25,.25,2.],[.6,-1.,0.],[-2,-2,0.],[1.,1.,0.]])
        d=distance(self.fn,p,np.array([[0,1,2]]),q)
        np.testing.assert_allclose(d,[2.,1.,np.sqrt(8),np.sqrt(.5)],atol=1.e-12)

    def test_bvh_against_all_planes(self):
        rng=np.random.default_rng(73)
        z=rng.uniform(-2,2,61)
        p=np.concatenate([np.array([[-4.,-4.,h],[5.,-4.,h],[-4.,5.,h]])for h in z])
        q=rng.uniform(-.4,.4,(800,3))
        ref=np.min(np.abs(q[:,2,None]-z[None,:]),axis=1)
        a=np.arange(len(p)).reshape(-1,3)
        for n in (1,2):
            np.testing.assert_allclose(distance(self.fn,p,a,q,n),ref,atol=1.e-12)
        with self.assertRaises(ValueError):
            distance(self.fn,p,a+1,q)
        with self.assertRaises(ArithmeticError):
            distance(self.fn,p,a,q,0)

    def test_single_point_and_axis_sort(self):
        p=np.array([[1.,1.,1.]]*3)
        d=distance(self.fn,p,np.array([[0,1,2]]),np.array([[0.,0.,0.]]))
        np.testing.assert_allclose(d,np.sqrt(3.))
        g=np.array([[0.,0.,1.,1,0,0,0,.001,.2,.008,.6]])
        xyz,size=probes(g)
        self.assertEqual(xyz.shape,(1,5,3))
        np.testing.assert_allclose(size,[.2])
        np.testing.assert_allclose(xyz[0,1],[0.,.34,1.])
        np.testing.assert_allclose(xyz[0,4],[0.,0.,1.-.008*1.7])
