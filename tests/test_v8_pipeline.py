import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from threading import Event

from splatgain.v8_pipeline import schedule
from splatgain.v8_stream import pipeline


class StagedMapping(unittest.TestCase):
    def test_tracking_and_seed_overlap_but_keep_indices(self):
        first=Event()
        second=Event()
        def track(f,d,native,threads):
            if f=="b":
                second.set()
                self.assertTrue(first.wait(5))
            return f,d
        def build(task):
            f,d=task.result()
            if f=="a":
                first.set()
                self.assertTrue(second.wait(5))
            return f,d.name
        with patch("splatgain.v8_pipeline.tracked",track),patch("splatgain.v8_pipeline.seed",build):
            with ThreadPoolExecutor(1)as t,ThreadPoolExecutor(1)as b:
                jobs=schedule(["a","b","c"],Path("."),None,4,t,b)
                self.assertEqual([j.result()for j in jobs],[("a","0000"),("b","0001"),("c","0002")])

    def test_tracking_failure_breaks_its_output(self):
        with patch("splatgain.v8_pipeline.tracked",side_effect=ValueError("tracking failed")):
            with ThreadPoolExecutor(1)as t,ThreadPoolExecutor(1)as b:
                j,=schedule(["a"],Path("."),None,1,t,b)
                with self.assertRaisesRegex(ValueError,"tracking failed"):
                    j.result()
                with self.assertRaises(ValueError):
                    schedule(["b"],Path("."),None,0,t,b)

    def test_model_and_transport_flags_are_explicit(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/"map"
            for k,w,d in (("none",Path("file"),"abc"),("joint",None,""),("pool",Path("x"),"")):
                with self.assertRaisesRegex(ValueError,"weights"):
                    pipeline([Path(".")],dest,None,w,d,k,"learned",0,0,1,160)
            with self.assertRaisesRegex(ValueError,"adjoint"):
                pipeline([Path(".")],dest,None,None,"","none","learned",0,0,1,160,adjoint=Path("l"))
            self.assertFalse(dest.exists())


if __name__=="__main__":
    unittest.main()
