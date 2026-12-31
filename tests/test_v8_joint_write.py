import unittest
import torch
from splatgain.v8_birth import paired
from splatgain.v8_joint_write import moved,correct,pair_error


class PhysicalWarp(unittest.TestCase):
    def make_record(self):
        original=torch.eye(4,dtype=torch.double).float().repeat(8,1,1)
        depth=torch.full((8,64,80),1500,dtype=torch.int32)
        rgb=torch.full((8,64,80,3),122,dtype=torch.uint8)
        return paired(original,(60.,60.,40.,32.),depth,rgb,torch.arange(8)%2,4)[0]

    def test_owner_not_just_selected_points(self):
        q=self.make_record()
        dx=torch.zeros(len(q["pose"]),6)
        dx[0,0]=.5
        camera=correct(q,dx)
        cloud=moved(q,camera)
        affected=q["owner"]==0
        self.assertGreater(int(affected.sum()),128)
        self.assertTrue(torch.equal(q["b"][~affected],cloud[~affected]))
        self.assertTrue(torch.equal(q["b"][:,7:],cloud[:,7:]))
        torch.testing.assert_close(cloud[affected,0]-q["b"][affected,0],torch.full_like(cloud[affected,0],-.02))
        rv=camera[q["owner"]]
        local=torch.einsum("bi,bij->bj",cloud[:,:3]-rv[:,:3,3],rv[:,:3,:3])
        torch.testing.assert_close(local,q["centre"])

    def test_camera_gradient_survives_reprojection(self):
        q=self.make_record()
        dx=(torch.ones(len(q["pose"]),6)*.1).requires_grad_()
        pose=correct(q,dx)
        cloud=moved(q,pose)
        diff=cloud[:,:3]-q["b"][:,:3]
        loss=diff.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(dx.grad).all())
        self.assertTrue((dx.grad.norm(dim=1)>0).all())
        same=pair_error(pose,pose)
        self.assertTrue(all(float(v.detach())==0. for v in same))


if __name__=="__main__":
    unittest.main()
