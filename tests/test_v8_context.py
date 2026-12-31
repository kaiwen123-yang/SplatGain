import unittest
import numpy as np
import torch
from splatgain import v8_context as ctx,v8_unranged as op
from splatgain.v8_support import parameters
from splatgain.v8_radiance import encode as directional
from splatgain.v5_wire import encode


class Context(unittest.TestCase):
    def test_angular_header_and_known_pixels(self):
        t=np.eye(4)[None]
        c=np.zeros((1,3,5,3),dtype="u1")
        z=np.full((1,3,5),5000,dtype="uint16")
        k=(4.,4.,2.,1.)
        blank=ctx.means((t,c,z),k)
        self.assertTrue((op.unpack(blank,"cpu")==13).all())
        z[0,1,2]=0
        c[0,1,2]=255
        buf=ctx.means((t,c,z),k)
        values=op.unpack(buf,"cpu")
        self.assertEqual(int((values!=13).sum()),3)
        rot=torch.eye(3)[None]
        K=torch.tensor([[4.,0.,2.5],[0.,4.,1.5],[0.,0.,1.]])
        idx=op.angular(K,rot,3,5)[0,1,2]
        self.assertEqual(int((values[idx]>13).sum()),3)
        g=np.zeros((4,14),dtype="f")
        g[:,3]=1
        g[:,7:10]=.1
        part=encode(g)
        plain=len(part).to_bytes(4,"little")+part*2
        rgb=np.zeros((8,3),dtype="u1")
        original=directional(plain,rgb,np.zeros((8,3,1),dtype="i1"))
        reconstructed,tab=ctx.split(buf+original,"cpu")
        self.assertEqual(original,reconstructed)
        torch.testing.assert_close(tab,op.decode_bytes(values).float())
        with self.assertRaises(ValueError):
            ctx.split(buf+plain,"cpu")
        with self.assertRaises(ValueError):
            ctx.split(buf[1:]+original,"cpu")

    def test_scale(self):
        g=torch.ones(4,14)
        v=torch.ones(4,12)
        ratios=[parameters(g,v,s)[-1]for s in (0.,.25,1.)]
        torch.testing.assert_close(ratios[0],torch.ones(4))
        self.assertTrue(torch.all(ratios[0]>ratios[1])and torch.all(ratios[1]>ratios[2]))
        with self.assertRaises(ValueError):
            parameters(g,v,-1.)
