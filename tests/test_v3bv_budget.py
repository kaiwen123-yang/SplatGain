"""Numerical tests of finite, multicontributor footprint changes."""
from itertools import product
import unittest
import numpy as np
from splatgain.v3bu_fragments import Sites
from splatgain.v3x_compact import unpack,pack
from splatgain.v3bu_guard import covariance,incidence,patch
from splatgain.v3bv_liability import apportion,select,elongated,losses,decision,combine,mass


class BudgetTest(unittest.TestCase):
    def test_optical_path(self):
        rng=np.random.default_rng(190)
        old=rng.uniform(.01,2.,800)
        new=old*rng.uniform(0.,1.,len(old))
        groups=rng.integers(0,200,len(old))
        credit,isolated,gain=apportion(old,new,groups,200)
        points,weights=np.polynomial.legendre.leggauss(40)
        numeric=np.zeros_like(credit)
        for x,w in zip(.5*(1.+points),.5*weights):
            tau=np.bincount(groups,weights=x*new+(1.-x)*old,minlength=200)
            numeric+=w*np.exp(-tau[groups])*(old-new)
        np.testing.assert_allclose(credit,numeric,atol=1.e-12)
        self.assertTrue((credit>=isolated-1.e-12).all())

    def test_conflict(self):
        before=np.full(8,5.)
        net,alone,_=apportion(before,before*0.,np.zeros(8,int),1)
        self.assertGreater(net.sum(),.999)
        self.assertLess(alone.sum(),1.e-10)
        with self.assertRaises(ValueError):
            apportion(before,before+1.,np.zeros(8,int),1)

    def test_fractional_relaxation(self):
        rng=np.random.default_rng(218)
        subsets=np.array(list(product([0.,1.],repeat=9)))
        for _ in range(120):
            value=rng.normal(size=9)
            price=rng.uniform(0.,2.,9)
            price[2]=0.
            budget=rng.uniform(0.,5.)
            q,achieved,ceiling=select(value,price,budget)
            exact=(subsets@value)[subsets@price<=budget].max()
            self.assertLessEqual(price[q].sum(),budget+1.e-10)
            self.assertLessEqual(achieved,exact+1.e-10)
            self.assertGreaterEqual(ceiling,exact-1.e-10)
            self.assertLessEqual(ceiling-achieved,max(0.,value.max())+1.e-10)

    def test_orientation_and_packet(self):
        g=np.zeros((12,14),dtype="f")
        g[:,3]=1.;g[:,2]=1.;g[:,7:10]=[.012,.012,.0024];g[:,10:]=.9
        g[-1,7:10]=[.0025,.0025,.0005]
        p=pack(g)
        sites=Sites(np.zeros(1,dtype=int),np.array([[320,240]]),np.array([[0.,0.,1.]]),
            np.array([[4,0]]),np.full((1,2),2.),np.array([.002]),np.array([4]),np.array([0]),np.array([3]))
        T=np.eye(4)[None];K=np.array([[500.,0.,320.],[0.,500.,240.],[0.,0.,1.]])
        reserved=np.array([11])
        expected=[]
        for flip in (False,True):
            new=elongated(p,sites,reserved,T,K,flip)
            f=unpack(new)
            _,_,M=covariance(f[reserved],sites.source,T,K)
            self.assertEqual(bool(M[0,0]>M[0,2]),flip)
            contract=incidence(f,sites,T,K)
            bound=contract.limit.copy()
            bound[reserved]=1.
            target=patch(new,bound)
            account=losses(f,unpack(target),sites,reserved,contract,T,K)
            take,cost,upper,scale=decision(account,"paired")
            self.assertGreaterEqual(upper,cost)
            out=combine(new,target,take)
            self.assertTrue(np.array_equal(unpack(out)[reserved],f[reserved]))
            expected.append(mass(f)[11])
        self.assertEqual(expected[0],expected[1])


if __name__=="__main__":
    unittest.main()
