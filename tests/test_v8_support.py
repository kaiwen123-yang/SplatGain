"""Physical covariance, camera visibility and compact representation checks."""
from hashlib import sha256
import os
from pathlib import Path
import struct
import unittest

import numpy as np
import torch

from splatgain import v8_support as op,v8_radiance as light,v5_wire as wire


def flat(n):
    g=torch.zeros(n,14)
    g[:,2:4]=1.
    g[:,7:9]=.1
    g[:,9]=.01
    g[:,10:]=.4
    return g


class Support(unittest.TestCase):
    def test_ellipse_orientation_volume_and_stationarity(self):
        gen=torch.Generator().manual_seed(421)
        g=flat(256).double()
        g[:,7:9]*=.2+torch.rand(256,2,generator=gen)
        stats=torch.zeros(256,12,dtype=torch.double)
        stats[:,4:8]=torch.randint(10,40,(256,4),generator=gen)
        stats[:,8:]=torch.randint(0,11,(256,4),generator=gen)
        p=op.parameters(g,stats)
        y=op.edited(g,p,"full")
        u,v,w=op.precision(stats)
        precision=torch.stack([u,v,v,w],1).reshape(-1,2,2)
        j=y[:,3]
        k=y[:,6]
        a,b=j*j-k*k,2.*j*k
        rotation=torch.stack([a,-b,b,a],1).reshape(-1,2,2)
        new=rotation@torch.diag_embed(y[:,7:9].square())@rotation.transpose(1,2)
        root=torch.diag_embed(g[:,7:9])
        torch.testing.assert_close(new,root@torch.linalg.inv(precision)@root)
        old_mass=g[:,7:9].prod(1)*g[:,10]
        new_mass=y[:,7:9].prod(1)*y[:,10]
        torch.testing.assert_close(new_mass,torch.minimum(old_mass,y[:,7:9].prod(1)))
        iso=op.edited(g,p,"isotropic")
        torch.testing.assert_close(iso[:,7:9].prod(1),y[:,7:9].prod(1))
        self.assertTrue((torch.linalg.eigvalsh(precision)>=1.-1.e-12).all())

    def test_no_evidence_and_clipped_shift(self):
        g=flat(3)
        stats=torch.zeros(3,12)
        args=op.parameters(g,stats)
        for name in op.METHODS:
            torch.testing.assert_close(op.edited(g,args,name),g)
        stats[:,0]=torch.tensor([.09,-.09,.03])
        stats[2,1]=1.
        result=op.edited(g,op.parameters(g,stats),"normal")
        torch.testing.assert_close(result[:,2],torch.tensor([1.035,.965,1.01]))

    def test_binary_identity_and_bounded_updates(self):
        n=40
        g=flat(n)
        g[:,0]=torch.arange(n)*.02
        g[:,2]=torch.linspace(.6,2.1,n)
        buf=wire.encode(g.numpy())
        slopes=np.ones((n*2,3,3),dtype="i1")
        raw=light.encode(struct.pack("<I",len(buf))+buf+buf,np.full((n*2,3),102,dtype="u1"),slopes)
        fields,_=light.unpack(raw)
        self.assertEqual(op.rewrite(raw,fields),(raw,0))
        fields[0][1,0]=100.
        fields[0][1,10]=1.
        mod,clipped=op.rewrite(raw,fields)
        self.assertEqual(clipped,1)
        read,codes=light.unpack(mod)
        self.assertAlmostEqual(float(read[0][1,0]),float(g[-1,0]))
        self.assertEqual(len(raw),len(mod))
        self.assertTrue(np.array_equal(np.vstack(codes),slopes))
        self.assertTrue(np.array_equal(read[1],fields[1]))
        self.assertEqual(sha256(mod[:-32]).digest(),mod[-32:])

    @unittest.skipUnless(torch.cuda.is_available() and "SG_RUN" in os.environ,"CUDA and a built support module required")
    def test_physical_occlusion_and_conflicts(self):
        lib=Path(os.environ["SG_RUN"])/"support_field/tangent.so"
        if not lib.is_file():
            self.skipTest("compile the support module first")
        z=np.full((4,201,201),5000,dtype="uint16")
        z[:,100,[92,108]]=10000
        z[:,[92,108],100]=2500
        z[1]=0
        t=np.tile(np.eye(4),(4,1,1))
        result=op.gather(flat(1).cuda(),t,z,(50.,50.,100.,100.),lib).cpu()[0]
        torch.testing.assert_close(result,torch.tensor([0.,3.,3.,0.,6.,0.,6.,6.,6.,0.,0.,0.]),atol=1.e-5,rtol=0.)
