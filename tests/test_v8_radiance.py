import unittest
import numpy as np
import torch

from splatgain.v5_wire import encode as pack
from splatgain.v8_radiance import (SCALE,features,moment,fit,certify,appearance,encode,unpack)


class ColourModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(471)
        self.old=torch.randint(0,256,(91,3)).double()/255.
        self.obs=torch.rand(32,3,dtype=torch.double)
        self.p=torch.randn(91,3,dtype=torch.double)
        self.g=torch.cat((self.p,torch.zeros((91,8),dtype=torch.double),self.old),1)
        weights=torch.rand(32,91,dtype=torch.double)
        self.mass=weights
        self.err=torch.randn(32,91,3,dtype=torch.double)*.21
        self.data=torch.cat((weights[:,:,None]*self.err,weights[:,:,None]),2)
        self.mom=moment(self.p,self.obs,self.data)

    def test_source_quadratic_and_cube(self):
        ref=None
        for d in (0,1,3):
            c,u,score=fit(self.mom,self.old,d)
            self.assertEqual(u.dtype,torch.int8)
            self.assertTrue((score<=0).all())
            if ref is None:
                ref=score
            self.assertTrue((score<=ref+1.e-12).all())
            x=features(self.p,self.obs)[:,:,1:]
            delta=c.double()/255.-self.old
            if d:
                delta=delta+torch.einsum("vni,nij->vnj",x,u.double()/SCALE)
                self.assertTrue((u.double().norm(dim=1)/SCALE<=
                                 torch.minimum(c,255-c).double()/255.+1.e-12).all())
            value=self.mass[:,:,None]*(delta.square()-2.*delta*self.err)
            torch.testing.assert_close(value.sum((0,2)),score,atol=1.e-10,rtol=1.e-10)

    def test_overlapping_rays_bound(self):
        n=28
        optical=torch.rand(n,91,dtype=torch.double)
        optical=optical/(optical.sum(1,keepdim=True)+.75)
        error=torch.randn(n,3,dtype=torch.double)*.15
        m=torch.cat((optical[:,:,None]*error[:,None,:],optical[:,:,None]),2)
        stats=moment(self.p,self.obs[:n],m)
        for d in (0,1,3):
            byte,code,bound=fit(stats,self.old,d)
            g=self.g.clone()
            g[:,11:]=byte.double()/255.
            changed=appearance(g,code,self.obs[:n])-self.old
            shift=(optical[:,:,None]*changed).sum(1)
            true=((shift-error).square()-error.square()).sum()
            self.assertLessEqual(true,bound.sum()+1.e-10)

    def test_no_support_and_single_direction(self):
        for d in (1,3):
            byte,code,bound=fit(torch.zeros_like(self.mom),self.old,d)
            torch.testing.assert_close(byte.double()/255.,self.old)
            self.assertTrue((code==0).all()and(bound==0).all())
            m=moment(self.p,self.obs[:1],self.data[:1])
            self.assertEqual(float(fit(m,self.old,d)[1].abs().max()),0.)

    def test_content_preservation(self):
        data=self.g.float().numpy()
        data[:,3]=1.
        data[:,7:10]=.031
        data[:,10]=.64
        a,b=pack(data[:32]),pack(data[32:])
        base=len(a).to_bytes(4,"little")+a+b
        for d in (0,1,3):
            c,u,_=fit(self.mom,self.old,d)
            raw=encode(base,c.numpy(),u.numpy())
            pair,code=unpack(raw)
            from splatgain.v5_wire import decode
            np.testing.assert_array_equal(np.concatenate(pair)[:,:11],
                                           np.concatenate((decode(a),decode(b)))[:,:11])
            np.testing.assert_array_equal(np.concatenate(code),u.numpy())
            np.testing.assert_array_equal((255.*np.concatenate(pair)[:,11:]).round().astype('u1'),c.numpy())
            self.assertRaises(ValueError,unpack,raw[:-1]+bytes([raw[-1]^64]))

    def test_view_dependence_and_reverse(self):
        direction=torch.tensor([[.02,.08,-.14]],dtype=torch.double)
        delta=torch.einsum("vni,ji->vnj",features(self.p,self.obs*6)[:,:,1:],direction)
        mass=torch.ones_like(delta)
        values=torch.cat((delta.expand(-1,-1,3),mass),-1)
        stats=moment(self.p,self.obs*6,values)
        base=torch.full_like(self.old,128./255.)
        c,u,score=fit(stats,base,1,.005)
        self.assertGreater((score<0.).sum().item(),80)
        g=self.g.clone()
        g[:,11:]=c.double()/255.
        pos=appearance(g,u,self.obs*6)
        neg=appearance(g,u,self.obs*6,mode="reverse")
        self.assertLess(float((pos-base-delta).square().mean()),.0002)
        self.assertGreater(float((neg-base-delta).square().mean()),.003)
        torch.testing.assert_close(score,certify(stats,base,c,u))
