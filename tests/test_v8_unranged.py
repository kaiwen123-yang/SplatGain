import unittest
import torch
from splatgain import v8_unranged as op


class UnrangedTest(unittest.TestCase):
    def test_world_rotation_and_sign(self):
        K=torch.tensor([[1.,0.,.5],[0.,1.,.5],[0.,0.,1.]])
        R=torch.tensor([[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],[[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]])
        x=op.angular(K,R,1,1)
        self.assertEqual((x.reshape(-1)//op.SIDE**2).tolist(),[4,0])
        self.assertEqual((op.angular(K,-R,1,1).reshape(-1)//op.SIDE**2).tolist(),[5,1])
        rays=torch.randn((10,12,13,3),generator=torch.Generator().manual_seed(451))
        self.assertTrue(torch.equal(op.index(rays),op.index(rays*2)))
        self.assertTrue(((op.index(rays)>=0)&(op.index(rays)<op.CELLS)).all())

    def test_quantised_minimum(self):
        torch.manual_seed(119)
        stats=torch.randn(97,4,dtype=torch.double)
        stats[:,0]=stats[:,0].abs()*8
        code=op.solve(stats)
        decoded=op.decode_bytes(code)
        levels=op.decode_bytes(torch.arange(256,dtype=torch.uint8))
        target=stats[:,1:]/(stats[:,:1]+op.RIDGE)
        self.assertTrue(torch.allclose((decoded-target).abs(),(levels-target[...,None]).abs().amin(2)))
        self.assertTrue((op.cost(stats,code,True)<=0.).all())
        self.assertAlmostEqual(float(levels[0]),-.05)
        self.assertEqual(float(levels[13]),0.)
        self.assertAlmostEqual(float(levels[-1]),.95)

    def test_no_surface_and_foreground(self):
        shape=(4,2,3)
        stats=torch.zeros(4,op.CELLS,4,dtype=torch.double)
        ids=torch.zeros(shape,dtype=torch.long)
        z=torch.zeros(shape,dtype=torch.int32)
        x=torch.full((*shape,3),.05)
        rgb=torch.full_like(x,255,dtype=torch.uint8)
        t=torch.ones(shape)
        op.accumulate(stats,ids,rgb,x,z,t,0)
        codes=op.fitted(stats)
        self.assertEqual(int(stats[0,:,0].sum()),24)
        self.assertTrue((codes["measured"]==13).all())
        self.assertTrue((codes["fit"]==codes["cross"]).all())
        table=op.decode_bytes(codes["fit"]).float()
        self.assertTrue(torch.equal(x,op.apply(x,0*t,ids,table)))
        self.assertTrue((op.apply(x,t,ids,table)>.85).all())
        self.assertTrue(torch.count_nonzero(z)==0)

    def test_unsupported_and_conflict(self):
        stats=torch.zeros(4,op.CELLS,4,dtype=torch.double)
        stats[1,0]=torch.tensor([10.,5.,5.,5.])
        stats[2,0]=torch.tensor([1.,-.5,-.5,-.5])
        code=op.fitted(stats)
        self.assertTrue((code["fit"][0]>13).all())
        self.assertTrue((code["cross"]==13).all())
        self.assertTrue((code["fit"][1:]==13).all())
        data=op.encode(code["fit"])
        self.assertEqual(len(data),op.SIZE)
        self.assertTrue(torch.equal(op.unpack(data,"cpu"),code["fit"]))
        for damaged in (data[:-1],data[:20]+b"\x00"+data[21:],data+b"x"):
            with self.assertRaises(ValueError):
                op.unpack(damaged,"cpu")

    def test_linear_and_grid_cost(self):
        g=torch.Generator().manual_seed(1234)
        shape=(4,7,9)
        ids=torch.randint(0,5,shape,generator=g)
        obs=torch.randint(0,256,(*shape,3),generator=g,dtype=torch.uint8)
        z=torch.randint(0,6000,shape,generator=g)
        t=torch.rand(shape,generator=g)
        x=torch.rand((*shape,3),generator=g)
        stats=torch.zeros((4,op.CELLS,4),dtype=torch.double)
        op.accumulate(stats,ids,obs,x,z,t,0)
        q=op.fitted(stats)["fit"]
        v=stats[1]+stats[2]
        actual=(x-obs.float()/255.).double()
        proposed=actual+t.double()[...,None]*op.decode_bytes(q)[ids]
        change=(proposed.square()-actual.square())[z<1500].sum()
        self.assertAlmostEqual(float(op.cost(v,q).sum()),float(change),places=5)
