"""Tests against direct quadratic evaluation at independently solved camera states."""
import unittest

try:
    import torch
    from splatgain.v3ae_factors import Factors,objective
    from splatgain.v3bd_predict import local,build,split,Envelope,coefficient,best,fraction
except ImportError:
    torch=None


@unittest.skipUnless(torch,"requires torch")
class TestAlternatives(unittest.TestCase):
    def setUp(self):
        self.rng=torch.Generator().manual_seed(778)
        self.states=torch.cartesian_prod(torch.tensor([0.,.45,.9],dtype=torch.double),
            torch.tensor([-.25,0.,.75],dtype=torch.double))

    def random(self,*shape):
        return torch.randn(*shape,dtype=torch.double,generator=self.rng)

    def terms(self,q=6,d=10):
        X=self.random(q*2,d)
        C=torch.diag(self.random(q*2).sigmoid()+.3)
        # Each observation depends on one action, preserving diagonal action precision.
        H=X.T@X+torch.eye(d,dtype=torch.double)
        return Factors(H,self.random(d),C.diag()**2+.3,self.random(2*q),C@X)

    @staticmethod
    def direct(a,b,u,t):
        x=torch.linalg.solve(a.H,a.f-t*a.U.T@u.flatten())
        return objective(b,x,u.flatten())

    def validate(self,P,Q):
        transfer=build(P,Q)
        coefficients=Envelope.load(transfer.dump(),"cpu")
        u=self.random(len(P.d)//2,2)*.3
        def value(v,t):
            return .5*(self.direct(P,Q,v,t)+self.direct(Q,P,v,t))
        for mode in ("all","zero","adaptive","global"):
            predicted,T=local(coefficients,u,self.states,mode)
            base=best(*coefficient(transfer,u)[:2])
            for i in range(len(u)):
                values=[]
                for k,v in enumerate(self.states):
                    test=u.clone()
                    test[i]=v
                    start,h1,end=[value(test,t) for t in (0.,.5,1.)]
                    curvature=4.*(end+start-2.*h1)
                    slope=end-start-.5*curvature
                    tstar=best(slope,curvature)
                    t=base if mode=="global" else tstar if mode=="adaptive" else float(mode=="all")
                    self.assertAlmostEqual(T[i,k].item(),float(t),places=9)
                    values.append(value(test,t))
                exact=torch.stack(values)-values[0]
                torch.testing.assert_close(predicted[i],exact,atol=1.e-10,rtol=1.e-9)

    def test_unequal_folds(self):
        for _ in range(4):
            self.validate(self.terms(),self.terms())

    def test_same_folds_recover_schur(self):
        p=self.terms()
        B=build(p,p)
        a=self.random(6,2)
        s,t=local(B,a,self.states)
        self.assertLess(float(abs(1.-t).max()),1.e-10)
        M=torch.diag(p.D)-p.U@torch.linalg.solve(p.H,p.U.T)
        d=p.d-p.U@torch.linalg.solve(p.H,p.f)
        for i in range(len(a)):
            result=[]
            for v in self.states:
                u=a.clone()
                u[i]=v
                q=u.flatten()
                result.append(.5*q@(M@q)-q@d)
            torch.testing.assert_close(s[i],torch.stack(result)-result[0])

    def test_input_gradient(self):
        c=build(self.terms(3,6),self.terms(3,6))
        x=self.random(3,2).requires_grad_(True)
        self.assertTrue(torch.autograd.gradcheck(lambda a:local(c,a,self.states)[0],(x,),eps=1.e-6,
                                                atol=1.e-5,rtol=1.e-4))

    def test_fold_construction(self):
        pairs=torch.zeros(3,3,27,dtype=torch.double)
        terms=torch.zeros(3,3,384,8,dtype=torch.double)
        terms[:,:,:,:2]=self.random(3,3,384,2).abs()
        mask=torch.tensor([True,False,True])
        p,a,b=split(pairs,terms,mask)
        for k in ("D","d"):
            torch.testing.assert_close((getattr(a,k)+getattr(b,k))/2,getattr(p,k))
        torch.testing.assert_close((a.H+b.H)/2,p.H[6:,6:])
        torch.testing.assert_close((a.U+b.U)/2,p.U[:,6:])
        with self.assertRaises(ValueError):
            split(pairs,terms,mask&False)

    def test_conflicting_evidence_turns_off_false_response(self):
        H=torch.eye(2,dtype=torch.double)
        y=torch.zeros(2,dtype=torch.double)
        D=torch.ones_like(y)*4.
        a=Factors(H,y,D,y,H)
        b=Factors(H,y,D,y,-H)
        x=torch.tensor([[.2,.3]],dtype=torch.double)
        self.assertEqual(float(fraction(build(a,b),x)),0.)
        self.assertEqual(float(fraction(build(a,a),x)),1.)
        self.assertEqual(float(fraction(build(a,a),x*0)),0.)
