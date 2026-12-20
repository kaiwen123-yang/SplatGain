"""The two intervention paths have equal cost and exact additive attribution."""
import unittest

from experiments.v3j_learn_cross import effects, cross

try:
    import torch
except ModuleNotFoundError:
    torch = None


class TestCross(unittest.TestCase):
    def test_interaction_halved(self):
        stats = effects(dict(direct=12.,shared=14.,exclusive=15.,network=21.))
        self.assertEqual(stats,dict(total=9.,shared=4.,exclusive=5.,interaction=4.))

    @unittest.skipIf(torch is None,'requires PyTorch')
    def test_real_action_and_exclusive_bundle(self):
        def sample(actions):
            a = torch.tensor(actions)
            return dict(act=a, points=a[:,None].float().expand(-1,19),
                        logits=torch.nn.functional.one_hot(a.bool().long(),4).float(),
                        revoke=a==1, defer=torch.zeros_like(a).bool())
        d = sample([1,2,0,3,0])
        n = sample([0,1,2,3,0])
        valid = torch.tensor([True,True,False,False,False])
        a,b,edits,swaps = cross(d,n,valid,3)
        self.assertEqual((edits,swaps),(1,1))
        self.assertEqual(a['act'].tolist(),[1,1,0,3,0])
        self.assertEqual(b['act'].tolist(),[0,2,2,3,0])
        self.assertTrue(torch.equal(a['points'][:,0],a['act'].float()))
        self.assertRaises(ValueError,cross,d,n,valid,2)
        self.assertRaises(ValueError,cross,d,n,valid & False,3)


if __name__=='__main__':
    unittest.main()
