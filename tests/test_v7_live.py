import unittest
from pathlib import Path
import tempfile
import numpy as np
from splatgain.v7_live import mapping_grid,restore


class Standalone(unittest.TestCase):
    def test_native_phase(self):
        z=np.arange(2*480*640,dtype=np.uint16).reshape(2,480,640)
        c=np.stack([z,z,z],axis=-1).astype("u1")
        k=[525.,525.,319.5,239.5]
        for width in (160,320,640):
            image,depth,K=mapping_grid(c,z,k,width)
            step=640//width
            shift=int(width<640)
            np.testing.assert_array_equal(image,c[:,shift::step,shift::step])
            np.testing.assert_array_equal(depth,z[:,shift::step,shift::step])
            np.testing.assert_allclose((np.arange(width)-K[2])/K[0],(np.arange(width)*step+shift-k[2])/k[0])
        with self.assertRaises(ValueError):
            mapping_grid(c,z,k,6400)

    def test_weights_are_checked_before_deserialization(self):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d)/"bad.pt"
            p.write_bytes(b"not a model")
            with self.assertRaisesRegex(ValueError,"weight mismatch"):
                restore("H","joint",p,"0"*64)


if __name__=="__main__":
    unittest.main()
