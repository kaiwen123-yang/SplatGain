import unittest
from types import SimpleNamespace
import torch
from splatgain.v3bl_contact import (Contact,integrated,commit,posterior,costs,sensor_rows,strengths,DELTA)


def setup():
    gen=torch.Generator().manual_seed(807)
    def sample(*shape):
        return torch.randn(*shape,generator=gen,dtype=torch.float64)
    c=Contact(sample(10,12)*.26,sample(10),sample(10).sigmoid(),torch.zeros(18,dtype=torch.float64))
    values=torch.cartesian_prod(torch.tensor([0.,.45,.90],dtype=torch.float64),
                                 torch.tensor([-.25,0.,.75],dtype=torch.float64))
    return c.check(),values


class PrecisionTest(unittest.TestCase):
    def test_exact_signed_change(self):
        c,v=setup()
        for a in (v[[0,1,3,5,8]],v[[2,3,0,0,7]]*.7):
            for volume in (False,True):
                scores,det,_,_=costs(c,a,v,volume=volume,partition=True)
                base=integrated(c,a,volume=volume)
                assert (det>0.).all()
                for i in range(len(a)):
                    for k in range(len(v)):
                        x=a.clone()
                        x[i]=v[k]
                        direct=integrated(c,x,volume=volume)-base
                        torch.testing.assert_close(scores[i,k],direct,rtol=1.e-11,atol=1.e-11)

    def test_continuous_differentiation(self):
        c,v=setup()
        a=(v[[1,6,3,5,0]]*.7+.05).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda u:costs(c,u,v),(a,),fast_mode=True))
        self.assertTrue(torch.autograd.gradcheck(lambda u:commit(c,u),(a,),fast_mode=True))

    def test_no_residual_or_optional_zero_action(self):
        c,v=setup()
        a=v[[7,7,5,2,0]]
        c.precision[2:4]=0.
        torch.testing.assert_close(costs(c,a,v)[1],torch.zeros(9,dtype=torch.float64))
        c.precision.zero_()
        torch.testing.assert_close(commit(c,a),c.anchor)
        torch.testing.assert_close(costs(c,a,v),torch.zeros((5,9),dtype=torch.float64))
        c.precision[2]=-1.
        with self.assertRaises(ValueError):
            c.check()

    def test_normal_equations(self):
        c,v=setup()
        a=v[[1,2,3,4,5]]
        u=strengths(a)
        y,e,_=posterior(c,u)
        g=y+c.direction.T@(c.precision*u.flatten()*e)
        self.assertLess(g.abs().max(),1.e-11)
        torch.testing.assert_close(DELTA*y,commit(c,a)[6:])
        self.assertFalse(commit(c,a)[:6].any())

    def test_evidence_orientation_and_censoring(self):
        d=torch.ones(2,19200,dtype=torch.float64)
        K=torch.tensor([[120.,0.,80.],[0.,120.,60.],[0.,0.,1.]],dtype=d.dtype)
        T=torch.eye(4,dtype=d.dtype).repeat(2,1,1)
        cloud=torch.zeros((2,19200,3),dtype=d.dtype)
        cloud[:,:,2]=1.
        n=-cloud
        prior=SimpleNamespace(T=T,K=K,xyz=cloud,normal=n,smooth=d.bool(),depth=d)
        owner=torch.tensor([0,1])
        field=torch.tensor([[0.,0.,1.01],[0.,0.,.99]],dtype=d.dtype)
        G,e,w=sensor_rows(prior,field,n[0,:2],owner)
        torch.testing.assert_close(G.sum(1),torch.zeros_like(G[:,0]))
        torch.testing.assert_close(G[0,0,2],e[0]*4.)
        self.assertTrue((e[0]<0.) and (e[1]>0.) and (w[:2]>0.).all())
        d[1]=0.
        self.assertFalse(sensor_rows(prior,field,n[0,:2],owner)[2].count_nonzero())
        d[1]=.5
        self.assertFalse(sensor_rows(prior,field,n[0,:2],owner)[2].count_nonzero())
        d[1]=3.
        self.assertFalse(sensor_rows(prior,field,n[0,:2],owner)[2].count_nonzero())


if __name__=="__main__":
    unittest.main()
