import torch
import unittest
from unittest.mock import patch
from splatgain.v7_static import remap,exchange,compress
from splatgain.v7_ownership import exchange as dynamic
from splatgain.v7_cavity import solve


class Shared(unittest.TestCase):
    def test_address(self):
        torch.manual_seed(38)
        for n in (1,2,17,4000):
            x=torch.randint(400000,(3,n))%max(1,n//2)
            active,idx=torch.unique(x,return_inverse=True)
            padded,group=remap(x)
            self.assertTrue(torch.equal(active,padded[:len(active)]))
            self.assertTrue(torch.equal(idx,group))
            self.assertTrue(torch.equal(padded[group],x))

    def test_multi_view(self):
        torch.manual_seed(37)
        q,k,v=torch.randn(3,7,59,4,8)
        ids=torch.randint(80,(7,59))
        for tag in (True,False):
            for score in (0.,.5,1.):
                support=torch.rand(7,59)>score
                a=dynamic(q,k,v,ids,support,tag)
                b=exchange(q,k,v,ids,support,tag)
                for x,y in zip(a,b):
                    torch.testing.assert_close(x,y)

    def test_active_system(self):
        torch.manual_seed(31)
        n,s,v=4,71,6
        rand=lambda *shape:torch.rand(n,s,*shape,dtype=torch.float64)
        normal=lambda *shape:torch.randn(n,s,*shape,dtype=torch.float64)
        for fraction in (0.,.4,1.):
            b=dict(J=normal(v,6),A=normal(v),B=normal(v),obs=normal(v),before=normal(v),resid=normal(),
                   L=normal(6),g=torch.empty((n*s,0),dtype=torch.float64),match=rand()>fraction,
                   id=torch.randint(39,(n,s)))
            params=(rand(v),rand(v),rand(),rand()+1.,rand()+2.)
            prior=(normal(6)[:,0],rand(6)[:,0]+80.)
            for leave in (True,False):
                original=solve(b,params,prior,leave=leave)
                with patch("splatgain.v7_cavity.compress",compress):
                    padded=solve(b,params,prior,leave=leave)
                for k in original:
                    torch.testing.assert_close(padded[k],original[k],rtol=1.e-9,atol=1.e-10)


if __name__=="__main__":
    unittest.main()
