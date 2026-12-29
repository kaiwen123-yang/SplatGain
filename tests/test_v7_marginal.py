import torch
import unittest
import numpy as np
from splatgain.v7_marginal import invoke
from splatgain.v7_pose import graph,correct
from experiments.v7_flow import rigid


class Projective(unittest.TestCase):
    def test_graph(self):
        U=np.repeat(np.eye(4)[None],4,0)
        U[1,:3,3]=[.020,-.012,.005]
        e=np.stack([np.r_[i,j,np.eye(3).ravel(),[0.,0.,0.],80,85,.10,.3,1.]for i in range(3)for j in range(i+1,4)])
        x,_=graph(U,e,reg=1.e-6)
        self.assertLess(np.linalg.norm(correct(U,x)[:,:3,3]),1.e-6)
        x,_=graph(U,e[:0])
        self.assertFalse(x.any())

    def test_rotation(self):
        from scipy.spatial.transform import Rotation
        X=np.random.default_rng(221).normal(size=(20,3))
        S=Rotation.from_rotvec([.07,-.01,.03]).as_matrix()
        Y=X@S.T+[1.,2.,3.]
        R,t=rigid(X,Y,np.ones(20))
        np.testing.assert_allclose(R,S,atol=1.e-10)
        np.testing.assert_allclose(t,[1,2,3],atol=1.e-10)

    @unittest.skipUnless(torch.cuda.is_available(),"needs CUDA")
    def test_exact_single_edits(self):
        # Sorted IDs: old, proposed birth, old. Repeat the same tile for two cameras.
        g=torch.zeros(3,14,device="cuda")
        g[:,10]=g.new_tensor([.65,.40,.55])
        g[:,11:]=g.new_tensor([[.2,.5,.4],[.7,.6,.4],[.25,.6,.9]])
        z=g.new_tensor([1.,2.,1.2])
        idx=torch.tensor([0,2,1],device=g.device)
        meta=dict(tile_size=16,isect_offsets=torch.tensor([0,3],device="cuda",dtype=torch.int32),
                    flatten_ids=torch.cat([idx,idx+3]).int(),depths=z.repeat(2),means2d=g.new_full((6,2),.5),
                    conics=g.new_tensor([[1,0,1]]*6))
        owners=torch.tensor([-1,-1,1],dtype=torch.int32,device=g.device)
        new=g.new_tensor([.08,.85,.55])
        info=g.new_zeros(3,18)
        truth=g.new_full((2,1,1),1.6)
        c=torch.full((2,1,1,3),112,device="cuda",dtype=torch.uint8)
        invoke(g,new,2,owners,truth,c,meta,info,0,1)
        def measure(a):
            w=a[idx]*torch.cat([g.new_ones(1),torch.cumprod(1-a[idx],0)[:-1]])
            d=(w*z[idx]).sum()/w.sum()
            rgb=(w[:,None]*g[idx,11:]).sum(0)+.05*(1.-w.sum())
            err=abs(d-1.6)
            value=(1.-((err-.06)/.08).clamp(0,1))*((w.sum()-.45)/.1).clamp(0,1)
            return torch.stack([value,((w.sum()-.40)/.25).clamp(0,1),
                      -err.clamp_max(.5)*.5-err.clamp_max(.1),-abs(rgb-112/255.).mean()])
        old=g.new_tensor([.65,.4,0])
        for j in range(3):
            a=old.clone()
            a[j]=new[j]
            estimated=info[j,[0,2,4,12]]-info[j,[1,3,5,13]]
            exact=(measure(a)-measure(old))*(1 if j==2 else 2)
            torch.testing.assert_close(estimated,exact,atol=5.e-6,rtol=1.e-5)
