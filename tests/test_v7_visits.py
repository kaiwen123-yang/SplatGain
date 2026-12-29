import unittest
import torch
import numpy as np
from splatgain.v7_visits import summarize,votes


def expected(field,k,T,depth,rgb,labels):
    n,h,w=depth.shape
    out=np.zeros((len(field),2,12))
    for i,p in enumerate(field):
        for j in range(n):
            a,b,z=np.linalg.inv(T[j])[:3]@np.r_[p[:3],1.]
            x=a*k[0]/z+k[2]
            y=b*k[1]/z+k[3]
            if not(.15<z<8.2 and 1<=x<w-2 and 1<=y<h-2):
                continue
            x,y=round(x),round(y)
            eps=min(.065,.014+.005*z*z)
            measured=depth[j,y,x]
            ok=.3<=measured<=8.
            neighbourhood=depth[j,y-1:y+2,x-1:x+2]
            err=np.abs(neighbourhood-z)
            valid=(neighbourhood>=.3)&(neighbourhood<=8.)
            match=(err<=eps)&valid
            loose=(err<.10)&valid
            difference=np.abs(rgb[j,y-1:y+2,x-1:x+2]/255.-p[11:]).mean(-1)
            e=difference[match].min() if match.any()else 1.
            cross=ok and measured-z>.10
            out[i,labels[j]]+=np.array([1,ok,ok and abs(measured-z)<=eps,cross,ok and z-measured>.1,
                   np.all(valid&(neighbourhood>z+.1)),match.any(),e<.08,loose.any(),cross and not loose.any(),
                   e if match.any()else 0.,err[valid].min()if loose.any()else 0.])
    return out


class GroupTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_exact_support(self):
        r=np.random.default_rng(32574)
        k=[94.,95.,35.,26.]
        T=np.tile(np.eye(4),(8,1,1))
        T[:,:3,3]=r.normal(0.,.04,(8,3))
        T[2,:2,:2]=[[0.,-1.],[1.,0.]]
        d=r.uniform(.8,1.6,(8,54,72)).astype("f")
        d[2]=0.
        d[4]=1.8
        c=r.integers(0,256,(8,54,72,3),dtype="u1")
        f=r.random((111,14)).astype("f")
        f[:,:2]-=.5
        f[:,2]+=.7
        labels=np.arange(8)%2
        make=lambda x:torch.as_tensor(x,device="cuda")
        actual=votes(make(f),k,T,make(d),make(c),labels)
        summarize(actual)
        ref=expected(f,k,T,d,c,labels)
        np.testing.assert_allclose(actual.cpu().numpy(),ref,rtol=1.e-4,atol=2.e-6)

    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_both_visits(self):
        a=torch.zeros(1,14,device="cuda")
        a[0,2]=1.
        T=np.tile(np.eye(4),(2,1,1))
        d=torch.ones(2,8,8,device="cuda")
        c=torch.zeros(2,8,8,3,dtype=torch.uint8,device="cuda")
        def run(labels):
            return summarize(votes(a,[4.,4.,4.,4.],T,d,c,labels))
        self.assertTrue(run([0,1])["verified"].item())
        d[1]=2.
        self.assertTrue(run([0,1])["opposed"].item())
        d[1,3,3]=0.
        self.assertFalse(run([0,1])["opposed"].item())
        with self.assertRaises(ValueError):
            run([0,0])


if __name__=="__main__":
    unittest.main()
