import unittest
import torch
from torch.nn.functional import normalize
from splatgain.v8_birth import equation,evidence,paired,lattice,world
from splatgain.v8_write_pose import pose_step


class MeasurementOwner(unittest.TestCase):
    def test_tangent_intersection_sign(self):
        dtype=torch.double
        t=torch.eye(4,dtype=dtype)[None].repeat(3,1,1)
        points=torch.tensor([[.1,.3,1.2],[-.5,.1,3.1],[.1,.1,2.]],dtype=dtype)
        normal=normalize(torch.tensor([[.3,-.1,.8],[.2,.3,1.],[-.3,.1,.7]],dtype=dtype),dim=-1)
        ray=points/points[:,2:]
        _,J,valid=equation(points,normal,ray)
        self.assertTrue(valid.all())
        def depth(update):
            cam=pose_step(t,update)
            p=torch.einsum("bi,bij->bj",points-cam[:,:3,3],cam[:,:3,:3])
            n=torch.einsum("bi,bij->bj",normal,cam[:,:3,:3])
            return equation(p,n,ray)[0]/.06
        for i in range(6):
            step=t.new_zeros((3,6))
            step[:,i]=1.e-5
            derivative=(depth(step)-depth(-step))/2.e-5
            torch.testing.assert_close(derivative,J[:,i],atol=1.e-8,rtol=1.e-7)

    def test_source_and_current_view_can_not_vote(self):
        t=torch.eye(4).repeat(8,1,1)
        tags=torch.arange(8)%2
        z=torch.full((8,48,64),1500,dtype=torch.int32)
        c=torch.full((8,48,64,3),197,dtype=torch.uint8)
        k=(45.,45.,32.,24.)
        g,_,_,_,_,_=lattice(t[:1],k,z[:1],c[:1])
        own=torch.zeros(len(g),dtype=torch.long)
        current=torch.ones_like(own)
        ref=evidence(g,t,k,z,c,tags,own,current)
        z[:2]=6000
        c[:2]=0
        self.assertTrue(torch.equal(ref,evidence(g,t,k,z,c,tags,own,current)))
        z[2:]=0
        self.assertFalse(torch.equal(ref,evidence(g,t,k,z,c,tags,own,current)))

    def test_new_points_stay_on_sensor_rays(self):
        t=torch.eye(4).repeat(8,1,1)
        z=torch.full((8,64,80),1500,dtype=torch.int32)
        c=torch.full((8,64,80,3),127,dtype=torch.uint8)
        a,b=paired(t,(62.,62.,40.,32.),z,c,torch.arange(8)%2,172)
        self.assertTrue(torch.equal(a["centre"],b["centre"]))
        self.assertTrue(torch.equal(a["a"],b["a"]))
        for record in (a,b):
            meta=record["packet"]
            self.assertEqual(len(meta["camera"]),4)
            self.assertTrue(torch.equal(meta["camera"],record["owner"][meta["ids"][...,1]]))
            self.assertTrue(torch.equal(meta["r"],meta["b"]))
            self.assertEqual(meta["observed"].shape,(4,128,2,6))
            self.assertLess(float((record["b"][:,3:7].norm(dim=-1)-1.).abs().max()),1.e-5)


if __name__=="__main__":
    unittest.main()
