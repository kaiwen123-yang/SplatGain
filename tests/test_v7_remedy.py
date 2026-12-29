import unittest
import torch
from splatgain.v7_remedy import displacement,attenuate,infer
from experiments.v7_protocol import arms,stages,ORDER,ACTORS,SEEDS,HELD,PLACE,ABSENT


class Remedy(unittest.TestCase):
    def fixture(self,repeat=1):
        shape=(3,repeat)
        ids=torch.zeros(shape,dtype=torch.long)
        high=torch.ones(shape)
        raw=dict(old=ids,match=ids==0,shift=high[...,None].expand(-1,-1,3),delta=high[...,None].expand(-1,-1,3),
              restore=high[...,None].expand(-1,-1,4),member=high,reward=high,effect=high[...,None].expand(-1,-1,3))
        return raw

    def test_one_vote_per_camera(self):
        field=torch.ones(3,14)
        a=displacement(field,self.fixture())
        b=displacement(field,self.fixture(9))
        torch.testing.assert_close(a,b)
        self.assertTrue(a[0].min()>0. and (a[1:]==0).all())
        obs=self.fixture()
        obs["match"][:]=False
        self.assertTrue((displacement(field,obs)==0.).all())

    def test_no_supervision(self):
        for key in ("teacher","goal","reference","restore","cause","cost","object","effect","utility"):
            with self.assertRaises(ValueError):
                infer(None,{key:torch.ones(1)})

    def test_single_contributor(self):
        g=torch.ones(4,14)
        new=torch.ones(7,14)*.5
        w=torch.tensor([0.,1.,0.,1.,0.,1.])
        t=attenuate(new,g,w,torch.tensor(.0),mode="balanced")
        self.assertTrue(torch.equal(t[0,:3],g[0,:3]))
        self.assertTrue(torch.equal(t[1,7:11],new[1,7:11]))
        self.assertTrue(t[4,10]==0. and t[5,10]==new[5,10])

    def test_registration(self):
        expected=arms()
        self.assertEqual(len(expected),len(set(expected)))
        self.assertEqual(len(expected),210)
        self.assertEqual(len(expected)*len(HELD),2310)
        self.assertNotIn(ABSENT,HELD)
        self.assertFalse(set(PLACE)&set(HELD))
        for family in ORDER:
            for j in SEEDS:
                for k in ACTORS[family]:
                    for case in ("same","primary"):
                        self.assertIn(f"{family}_{j}_{k}_{case}",expected)
        self.assertEqual(sum(len(group)for _,group in stages()),208)


if __name__=="__main__":
    unittest.main()
