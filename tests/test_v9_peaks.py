import unittest
import torch
from splatgain.v9_peaks import rule


class OverlapTest(unittest.TestCase):
    def test_repeated_self_occlusion(self):
        obs=torch.tensor([[.4,.4,1.,1.,.64,2.,0.,4.],[.7,.6,1.,1.02,.88,2.,1.,3.],
                          [.81,.7,1.2,1.,.943,2.,1.,5.],[.9,.7,2.,2.,.97,2.,2.,6.]])
        src=torch.tensor([2.,2.,2.,1.])
        z,take=rule(obs,src)
        torch.testing.assert_close(z,torch.tensor([2.,1.,1.2,1.]))
        self.assertEqual(take.tolist(),[False,True,True,False])
        v,mask=rule(obs,src,require_pair=True)
        self.assertEqual(mask.tolist(),[False,True,False,False])
        self.assertEqual(rule(obs,src,closest=True)[0][2].item(),1.)


if __name__=="__main__":
    unittest.main()
