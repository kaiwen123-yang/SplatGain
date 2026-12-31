import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from splatgain.v8_mesh import triangles,load,render


@unittest.skipUnless(shutil.which("g++"),"native triangle tests require g++")
class MeshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.home=Path(cls.tmp.name)
        src=Path(__file__).resolve().parents[1]/"src/splatgain/native/v8_mesh_depth.cpp"
        dst=cls.home/"mesh.so"
        subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC","-Wall","-Wextra","-Werror",src,"-o",dst],check=True)
        cls.fn=load(dst)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_obj_visibility_and_sign(self):
        path=self.home/"sample.obj"
        path.write_text("v -2 -2 2\nv 2 -2 2\nv 2 2 2\nv -2 2 2\nf 1/2/3 2 3 4\n"
                        "v -.6 .2 1\nv .6 .2 1\nv 0 .8 1\nf -1 -2 -3\n")
        v,f=triangles(path)
        self.assertEqual(f.shape,(3,3))
        a=render(self.fn,v,f,np.eye(4),(12.,12.,9.5,9.5),(20,20))
        b=render(self.fn,v,f,np.eye(4),(12.,-12.,9.5,9.5),(20,20))
        np.testing.assert_allclose(a,b[::-1])
        self.assertTrue(a[15,9]==1. and a[4,9]==2.)

    def test_oblique_plane_and_nonzero_origin(self):
        xyz=np.array([[-1.,-1.,1.], [1.,-1.,2.], [0.,1.,1.5]])
        pose=np.eye(4)
        pose[:3,3]=[.1,.02,.01]
        image=render(self.fn,xyz,np.array([[0,1,2]]),pose,(13.,12.,10.,10.),(21,21))
        y,x=np.where(image>0.)
        self.assertGreater(len(y),115)
        expected=1.54/(1.-.5*(x-10.)/13.)
        np.testing.assert_allclose(image[y,x],expected,rtol=1.e-11)

    def test_near_clip_matches_barycentric_ray(self):
        v=np.array([[-1.,-.5,-.25],[.8,-.5,1.4],[.1,.8,1.2]])
        out=render(self.fn,v,np.array([[0,1,2]]),np.eye(4),(20.,20.,9.5,9.5),(20,20))
        ref=np.zeros_like(out)
        for y,x in np.ndindex(out.shape):
            q=np.array([(x-9.5)/20,(y-9.5)/20,1.])
            u,w,d=np.linalg.solve(np.column_stack((v[1]-v[0],v[2]-v[0],-q)),-v[0])
            if min(u,w,1-u-w)>=-1.e-10 and d>=.05:
                ref[y,x]=d
        self.assertTrue((ref>0.).any())
        np.testing.assert_allclose(out,ref,atol=1.e-9)

    def test_invalid_indices(self):
        with self.assertRaises(ValueError):
            render(self.fn,np.ones((3,3)),np.array([[0,1,3]]),np.eye(4),(20,20,10,10),(20,20))
