import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from splatgain.v3b_input import decode, packets
from splatgain.stream import read_frames


class Intake(unittest.TestCase):
    def test_equal_registered_png_and_skipped_query(self):
        rng=np.random.default_rng(22)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            cv2.imwrite(str(root/'image.png'),rng.integers(0,256,(480,640,3),dtype=np.uint8))
            cv2.imwrite(str(root/'depth.png'),rng.integers(0,65536,(480,640),dtype=np.uint16))
            data=dict(id='0',timestamp=1.,rgb='image.png',depth='depth.png',
                      depth_scale=5000,K=np.eye(3).tolist())
            line=json.dumps(data)
            ref=next(read_frames([line],root))
            out=decode(root,line)
            np.testing.assert_array_equal(ref.rgb,out.rgb)
            np.testing.assert_array_equal(ref.depth,out.depth)
            with self.assertRaises(ValueError):
                decode(root,json.dumps(dict(data,pose=[])))
            with self.assertRaises(ValueError):
                decode(root,json.dumps(dict(data,rgb='../forbidden.png')))
            stream=[(0,0,line) for _ in range(41)]
            stream[39]=(0,0,'invalid held view')
            values=list(packets(root,stream,4,lambda:10.,lambda i:0.,True))
            self.assertEqual(len(values),40)
            self.assertFalse(any(i==39 for i,*_ in values))
            self.assertEqual([i for i,f,*_ in values if f is not None],list(range(0,41,4)))
