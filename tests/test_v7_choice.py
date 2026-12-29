import unittest
import torch
from splatgain.v7_alternatives import read
from splatgain.v7_choice import other_votes
from splatgain.v7_side import lateral,footprint


class Votes(unittest.TestCase):
    def test_no_direct_self_vote(self):
        g=torch.Generator().manual_seed(4451)
        u=torch.randn((3,9,6),generator=g,dtype=torch.double)
        weights=torch.rand((3,9),generator=g,dtype=torch.double)
        score=torch.randn((3,6),generator=g,dtype=torch.double)
        p,q=other_votes(score,u,weights)
        for j in range(9):
            w=weights.clone()
            w[:,j]=0
            expected=other_votes(score,u,w)[0]
            torch.testing.assert_close(q[:,j],expected)
        inp=u.requires_grad_()
        outcome=other_votes(score,inp,weights)[1][:,4,2].sum()
        grad,=torch.autograd.grad(outcome,inp)
        self.assertLess(float(grad[:,4].abs().max()),1.e-12)
        self.assertGreater(float(grad[:,5].abs().max()),0)

    def test_object_plane(self):
        x=torch.tensor([[0.,0.,.4]])
        z=torch.tensor([.4])
        v=torch.tensor([[1.,0.]])
        point=lateral(x,z,v,torch.eye(3)[None],[400.,400.,320.,240.],3)
        self.assertAlmostEqual(float(point[0,0]),.003)
        self.assertEqual(float(point[0,2]),float(z[0]))
        d=torch.tensor([[.4,.9],[1.1,.5]])
        where=torch.tensor([[-1,1],[2,0],[2,1]])
        out=footprint(where,d,torch.tensor([True,False,True]))
        torch.testing.assert_close(out,d.new_tensor([[0,.9],[1.1,0]]))

    @unittest.skipUnless(torch.cuda.is_available(),"needs CUDA")
    def test_optical_worlds(self):
        g=torch.zeros((3,14),device="cuda")
        z=g.new_tensor([1.,2.,3.])
        g[:,10]=g.new_tensor([.55,.5,.40])
        g[:,11:]=torch.eye(3,device="cuda")
        ids=torch.arange(3,dtype=torch.int32,device="cuda")
        meta=dict(height=1,width=1,tile_size=16,isect_offsets=ids[:1],flatten_ids=ids,
           depths=z[None],means2d=g.new_full((1,3,2),.5),conics=g.new_tensor([[[1.,0.,1.]]*3]))
        rgb=g.new_tensor([[[.12,.25,.65]]])
        d=g.new_tensor([[1.4]])
        result=read(g,meta,ids[:1].long()[None],d,rgb)[0,0]
        def render(v):
            T=1.;depth=0.;c=g.new_zeros(3)
            for a,y,r in v:
                depth=depth+T*a*y
                c=c+T*a*r
                T=T*(1-a)
            e=depth/(1-T)-d[0,0]
            return torch.stack([1-T,(e*5).clamp(-1,1),(c+.05*T-rgb[0,0]).abs().mean(),e.abs().clamp_max(.25)+.15*T])
        values=list(zip(g[:,10],z,g[:,11:]))
        old=[(g[0,10]*.18,z[0],g[0,11:])]+values[1:]
        born=values[:1]+[(g.new_tensor(.78),d[0,0],rgb[0,0])]+values[1:]
        for j,s in enumerate((values,old,born)):
            torch.testing.assert_close(result[4*j:4*j+4],render(s),atol=3.e-6,rtol=1.e-5)
