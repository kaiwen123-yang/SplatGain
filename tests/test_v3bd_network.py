"""Cross-check the matched network on a synthetic camera problem, including a legacy solve."""
import unittest
try:
    import torch
    from splatgain.v3ah_choices import Revision,Board,options
    from splatgain.v3ae_factors import Factors,objective
    from splatgain.v3bd_predict import build
    from splatgain.v3bd_network import Predict,KINDS,scores
except ImportError:
    torch=None


@unittest.skipUnless(torch,"requires torch")
class Transfer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4435)
        n=768
        U=torch.randn(n,6)*.003
        H=torch.eye(6)
        f=torch.randn(6)*.1
        D=torch.full((n,),1.)
        d=torch.randn(n)*.32
        g=U.view(-1,2,6)
        self.board=Board(H,f,U,(d-U@f).view(-1,2),D.view(-1,2),g@g.transpose(1,2),
                         torch.ones(n//2,2,dtype=torch.bool))
        self.left=Factors(H,f,D,d,U)
        self.right=Factors(H*1.1,f*.8,D*.7,d*.8,U+torch.randn_like(U)*.002)
        self.environ=build(self.left,self.right)
        self.features=torch.randn(2,192,19)

    def test_fixed_half_against_explicit_refit(self):
        values,_=options(self.board)
        u=torch.randn_like(self.board.direct)*.28
        got=scores(self.board,self.environ,u,values,"half")
        def test(a,b,act):
            x=torch.linalg.solve(a.H,a.f-.5*a.U.T@act)
            return objective(b,x,act)
        for i in (0,25,307):
            expected=[]
            for v in values:
                q=u.clone()
                q[i]=v
                a=q.flatten()
                expected.append(.5*(test(self.left,self.right,a)+test(self.right,self.left,a)))
            reference=(torch.stack(expected)-expected[0])/.35
            torch.testing.assert_close(got[i],reference,rtol=5.e-5,atol=4.e-5)

    def test_prior_and_forced_pose(self):
        base=Revision(19,"joint",width=48,heads=3)
        fit=Predict(19,"joint",width=48,heads=3)
        fit.load_state_dict(base.state_dict())
        labels=base(self.board,self.features,temperature=.4,hard=True)
        called=fit(self.board,self.environ,self.features,intervention="self",hard=True)
        for k in (0,1):
            torch.testing.assert_close(labels[k],called[k])
        values=[]
        for tag in ("none","stop","complete","stationary"):
            x,u,info=fit(self.board,self.environ,self.features,intervention=tag,hard=True)
            if tag=="stationary":
                self.assertEqual(float(x.abs().max()),0.)
            values.append(u)
        self.assertTrue(all(torch.equal(q,values[0]) for q in values))

    def test_same_parameter_and_update_scale(self):
        params=[]
        for kind in KINDS:
            net=Predict(19,kind,width=48,heads=3)
            params.append(sum(v.numel() for v in net.parameters()))
            x,u,obs=net(self.board,self.environ,self.features)
            (x.square().sum()+u.square().mean()).backward()
            self.assertGreater(net.heads[0][-1].weight.grad.norm().item(),0.)
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(0.<=obs["fraction"].item()<=1.)
        self.assertEqual(len(set(params)),1)
