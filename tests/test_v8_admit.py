import unittest
import torch
from splatgain.v8_admit import accept,candidates,decide,paired_votes


class Acceptance(unittest.TestCase):
    def test_motion_and_fixed_support(self):
        T=torch.eye(4).repeat(8,1,1)
        z=torch.full((8,64,96),1.2)
        c=torch.full((8,64,96,3),.5)
        i=torch.arange(0,8,2)
        j=i+1
        anchors=T[i]
        moved=anchors.clone()
        moved[:,2,3]=.03
        before=candidates(moved,T[j])
        k=(84.,84.,47.5,31.5)
        menu,n=accept(before,T,i,j,z,c,k)
        self.assertTrue((menu["guard"]==3).all()and (n>12).all())
        reverse,_=accept(candidates(T[j],moved),T,i,j,z,c,k)
        self.assertTrue((reverse["guard"]==0).all())
        with self.assertRaises(ValueError):
            paired_votes(before,T,i,i,z,c,k)

    def test_reindex_and_disjoint_exposure(self):
        T=torch.eye(4).repeat(10,1,1)
        z=torch.full((10,64,96),1.2)
        c=torch.full((10,64,96,3),.5)
        i=torch.tensor([1,3,5,7])
        j=torch.tensor([0,2,4,6])
        moved=T[j].clone()
        moved[:,2,3]=.03
        before=candidates(moved,T[j])
        k=(84.,84.,47.5,31.5)
        a,b=paired_votes(before,T,i,j,z,c,k)
        z[8:]=0.
        z[i]=1.23
        w,_=paired_votes(before,T,i,j,z,c,k)
        self.assertTrue((a[:,3].mean()>0.)and(w[:,3].mean()<0.))
        self.assertTrue((a[:,0]==0.).all() and b.any())

    def test_no_votes_no_motion(self):
        levels=decide(torch.randn(3,4,64),torch.zeros((3,64),dtype=torch.bool),1.5)
        self.assertTrue((levels==0).all())


if __name__=="__main__":
    unittest.main()
