"""Independent analytic checks for v3r motion, legal trades and visibility changes."""
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from splatgain.v3r_graph import correct,factors
from splatgain.v3r_policy import (CROSS,CUBES,JOBS,G,choose,charge,samples,compose,
                                    update,linearize,supported,FIELDS)
from splatgain.v3p_rays import SCALE,OLD,CHILD


class TestV3R(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(71)

    def test_arms(self):
        self.assertEqual(len(JOBS),43)
        self.assertEqual(len(set(JOBS)),43)
        self.assertEqual(set(CUBES['d'])&set(CUBES['m']),{'ttt'})
        self.assertEqual(len(CROSS),15)

    def test_provider_exchange(self):
        legal=torch.ones(G,6,dtype=torch.bool)
        legal[::2,3]=False
        p=SimpleNamespace(inputs={'legal':legal})
        q={k:(torch.randn(G,6),torch.randn(G,9)) for k in 'tdm'}
        for a in CROSS:
            v,par=choose(p,a,q)
            ref,_=choose(p,a[0]*3,q)
            self.assertEqual(charge(v),64)
            self.assertTrue(torch.equal(ref>=0,v>=0) and torch.equal(ref>=4,v>=4))
            self.assertIs(par,q[a[2]][1])
            active=v>=0
            score=q[a[1]][0].masked_fill(~legal,-torch.inf)
            score[(v[:,None]>=4)!=(torch.arange(6)>=4)]=-torch.inf
            self.assertTrue(torch.equal(score.argmax(1)[active],v[active]))

    def test_graph_first_and_cap(self):
        T=np.tile(np.eye(4),(4,1,1))
        labels=np.array([0,0,1,1])
        obs=[(2,0,np.array([.05,0,0,0,0,.01]))]
        P,d=correct(T,labels,obs)
        self.assertTrue(np.array_equal(P[0],T[0]))
        self.assertTrue(0<d[3,0]<d[2,0]<.05)
        self.assertLessEqual(np.linalg.norm(d[:,:3],axis=1).max(),.18)
        with self.assertRaises(ValueError):correct(T,labels,[])

    def test_loop_protection_limits_relative_twist(self):
        T=np.tile(np.eye(4),(4,1,1))
        labels=np.array([0,0,1,1])
        link=[(2,0,np.array([.07,0,0,0,0,.01]))]
        _,base=correct(T,labels,link)
        _,guarded=correct(T,labels,link,protect=[(2,0)])
        self.assertLess(np.linalg.norm(guarded[2]),np.linalg.norm(base[2]))
        self.assertTrue(np.array_equal(guarded[0],np.zeros(6)))

    def test_decomposition_interactions(self):
        from experiments.v3r_effects import decompose
        scores={key:3*(key[0]=='t')-2*(key[1]=='t')+4*(key[0:2]=='tt')+6*(key=='ttt') for key in CUBES['d']}
        r=decompose(scores,'d')
        self.assertEqual(r['location_review'],7.)
        self.assertEqual(r['same_cost_action'],2.)
        self.assertEqual(r['precision'],2.)
        self.assertEqual(r['change'],11.)
        self.assertLess(r['same_cost_action_min'],0.)

    def test_graph_lever_arm(self):
        t=np.tile(np.eye(4),(3,1,1))
        t[1,:3,3]=[.3,2.,-1.]
        t[2,:3,3]=[-1.,.8,1.4]
        J=factors(t,np.array([1]),np.array([2]))
        x=np.arange(12)*1.e-7
        disp=t[1,:3,3]-t[2,:3,3]
        expected=x[:3]-x[6:9]+disp-Rotation.from_rotvec(x[9:]).apply(disp)
        np.testing.assert_allclose((J@x)[:3],expected,atol=1.e-11)

    def test_compose(self):
        x=np.array([.0003,.0001,-.0001,.00007,.0001,-.0002])
        z=torch.tensor([.1,-.1,.2,.2,-.3,.3])
        d=z.numpy()*SCALE
        y=compose(x,z).numpy()*SCALE
        np.testing.assert_allclose(y[:3],Rotation.from_rotvec(d[3:]).apply(x[:3])+d[:3],atol=1.e-9)
        self.assertTrue((compose(x,100*z).reshape(2,3).norm(dim=1)<1.000001).all())

    def test_newborn_becomes_owner(self):
        field=torch.zeros(2,19)
        field[:,3:12]=torch.eye(3).flatten()
        field[:,2]=torch.tensor([1.,1.1])
        field[:,15]=5
        v=dict(T=torch.eye(4),uv=torch.zeros(1,2),lens=torch.tensor([1.,1.,0.,0.]),
               movable=False,gt=torch.ones(1),rgb=torch.zeros(1,3))
        g=dict(groups=[v],field=field)
        p=SimpleNamespace(x={'ids':torch.arange(2)})
        child=field[:1].clone()
        child[0,2]=.8
        edit=dict(children=child,use=torch.ones(2,dtype=torch.bool),points=field)
        self.assertEqual(samples(g,None,p)[0]['winner'].item(),0)
        self.assertEqual(samples(g,edit,p)[0]['winner'].item(),2)
        self.assertEqual(len(field),2)

    def test_schur_sign_and_revoke(self):
        n=32
        axes=torch.tensor([[0.,0.,1.]]*G)
        p=SimpleNamespace(x=dict(ids=torch.arange(204)),axes=axes)
        v=dict(gt=torch.full((n,),1.05),normal=axes[:n],ray=axes[:n],along=torch.ones(n),
               movable=True,slot=torch.zeros(n,dtype=torch.long))
        g=dict(groups=[v],field=torch.zeros(204,19))
        d=dict(T=torch.eye(4),z=torch.ones(n),a=torch.ones(n),
               ids=torch.tensor([[0,1,204]]*n),w=torch.tensor([[.2,.4,.4]]*n))
        plan=torch.full((G,),-1)
        plan[0]=4
        # An inactive contributor receives no gradient even on an occluding layer.
        base=dict(revoke=torch.zeros(204,dtype=torch.bool),delta=np.zeros(6),
                  points=g['field'].clone(),children=torch.zeros(1,19),use=torch.arange(204)<2,
                  shift=torch.zeros(1),growth=torch.zeros(1))
        log=dict.fromkeys(FIELDS,0)
        step=linearize(g,[d],p,plan,base,torch.zeros(G,9),log)
        self.assertEqual((log['old_coupled'],log['child_coupled']),(1,1))
        self.assertTrue(step[0][2]>0 and step[1][0]>0 and step[2][0]>0)
        base['revoke'][0]=True
        x=update(base,step,p,plan,1.)
        self.assertEqual(x['points'][0,2],0.)
        self.assertLessEqual(x['shift'].abs().max(),OLD)
        self.assertLessEqual(x['growth'].abs().max(),CHILD)

    def test_loss_cannot_buy_missing_hits(self):
        x=dict(hit=torch.ones(2),good=torch.ones(2),near=torch.zeros(2))
        self.assertTrue(supported([x],[x]))
        for y in [dict(x,near=torch.ones(2)),dict(x,hit=torch.zeros(2)),dict(x,good=torch.zeros(2))]:
            self.assertFalse(supported([x],[y]))


if __name__=='__main__':unittest.main()
