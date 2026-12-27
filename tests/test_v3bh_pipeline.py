import importlib.util
import os
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
import numpy as np


class TestPanels(unittest.TestCase):
    def test_whitening_and_response_in_pieces(self):
        rng=np.random.default_rng(6144)
        for width in (10,12,38,140):
            rows,d=70,18
            G=rng.normal(size=(d,d))
            L=np.linalg.cholesky(G@G.T+np.eye(d))
            U=rng.normal(size=(rows,d))
            a=rng.normal(size=rows)
            W=np.linalg.solve(L,U.T).T
            parts=[]
            influence=np.zeros(d)
            for pos in range(0,rows,width):
                B=np.linalg.solve(L,U[pos:pos+width].T).T
                parts.append(B)
                influence+=B.T@a[pos:pos+width]
            np.testing.assert_allclose(influence,W.T@a,atol=1.e-10)
            np.testing.assert_allclose(np.concatenate([q@influence for q in parts]),W@(W.T@a),atol=1.e-10)
            np.testing.assert_allclose(np.concatenate(parts),W,atol=1.e-10)


@unittest.skipUnless(os.getenv("SG_PIPE_TEST") and importlib.util.find_spec("psutil"),"requires the clock setup")
class TestProducer(unittest.TestCase):
    def trial(self,pipe,fail):
        from experiments.v3bh_pipeline import execute
        class Device:
            @staticmethod
            def nvmlDeviceGetComputeRunningProcesses(gpu):
                return []
        with TemporaryDirectory() as old:
            d=Path(old).resolve()
            producer=[sys.executable,"-B","-c",
                "import pathlib,sys; p=pathlib.Path('tracker/mav0'); p.mkdir(parents=True); "
                "p.joinpath('stamp').write_text('known'); sys.exit("+str(int(fail))+")"]
            consumer=[sys.executable,"-B","-c",
                "import sys,pathlib; p=pathlib.Path('tracker/mav0'); "
                +("assert sys.stdin.readline().strip()=='RGBD_COMPLETE'; " if pipe else "")
                +"assert (p/'cam0').is_symlink() and (p/'cam1').is_symlink(); "
                "assert (p/'stamp').read_text()=='known'; pathlib.Path('committed').touch()"]
            if fail:
                with self.assertRaises(RuntimeError):
                    execute(producer,consumer,os.environ.copy(),d,pipe,Device,None)
                self.assertFalse((d/"committed").exists())
            else:
                a,b,x,w,rows=execute(producer,consumer,os.environ.copy(),d,pipe,Device,None)
                self.assertTrue((d/"committed").exists())
                self.assertGreaterEqual(w+1.e-8,a+b-x)
                self.assertEqual(bool(x),pipe)
                self.assertTrue(rows)

    def test_closed_if_missing(self):
        self.trial(True,True)
        self.trial(False,True)

    def test_ready_on_success_only(self):
        self.trial(True,False)
        self.trial(False,False)
