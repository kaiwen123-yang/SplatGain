import unittest
from unittest.mock import patch
import os
from pathlib import Path
import numpy as np

with patch.dict(os.environ,{k:os.environ.get(k,str(Path.cwd())) for k in ("COR","LAST","DATA","BASE","OLD","VP","VQ","VR")}):
    from experiments.v3aa_camera import decision


class TestCameraSelection(unittest.TestCase):
    def test_temporal_contradiction(self):
        current = np.array([[.2,.2],[.26,.21],[.22,.22]])
        early = np.array([[.2,.2],[.19,.21],[.21,.22]])
        self.assertEqual(decision(current,early,True),(1,2))
        self.assertEqual(decision(current,early,False),(1,0))

    def test_missing_or_weak(self):
        x=np.array([[.21,.23]])
        self.assertEqual(decision(x,x,True),(0,0))
        u=np.r_[x,x+.0005]
        self.assertEqual(decision(u,u,True),(0,0))
        with self.assertRaises(ValueError):
            decision(x,u,True)
