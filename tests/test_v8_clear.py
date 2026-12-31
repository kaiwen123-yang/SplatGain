import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from splatgain.v8_clear import measure,update


@unittest.skipUnless(shutil.which("g++") and os.name=="posix","requires Linux g++ with OpenMP")
class VisibleEnds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=TemporaryDirectory()
        cls.lib=Path(cls.folder.name)/"footprint.so"
        source=Path(__file__).resolve().parents[1]/"src/splatgain/native/v8_clearance.cpp"
        subprocess.run(["g++","-std=c++17","-O3","-fopenmp","-shared","-fPIC","-Wall",
                        "-Wextra","-Werror",str(source),"-o",str(cls.lib)],check=True)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_axis_and_occlusion(self):
        z=np.full((3,31,31),5000,dtype="u2")
        z[0,15,12]=z[0,15,18]=10000
        z[1]=10000
        z[2]=2850
        g=np.zeros((1,14),dtype="f")
        g[0,2:4]=1.
        g[0,7:10]=.018
        g[0,10]=.75
        args=((g,g),[100.,100.,15.,15.],np.stack([np.eye(4)]*3),z,np.full((*z.shape,3),51,"u1"),self.lib)
        a,b=measure(*args,workers=1)
        c,d=measure(*args,workers=2)
        for v in (b,c,d):
            np.testing.assert_array_equal(a,v)
        np.testing.assert_array_equal(a[0,:5],[1,1,1,1,1])
        np.testing.assert_array_equal(a[0,11:15],[2,2,2,0])
        np.testing.assert_allclose(a[0,5:8],.2)
        h=update(g,a,"guard")
        self.assertLess(h[0,7],h[0,8])
        self.assertLess(h[0,10],g[0,10])
        self.assertTrue(np.isfinite(h).all())
        np.testing.assert_array_equal(update(g,a,"paint")[:,:11],g[:,:11])
