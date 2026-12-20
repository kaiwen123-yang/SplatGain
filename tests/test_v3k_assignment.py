import unittest
import torch
from splatgain.v3k_learn import Policy,labels,combine,objective
from splatgain.v3j_learn import plan


class Assignment(unittest.TestCase):
    def items(self):
        torch.manual_seed(11)
        return dict(static=torch.randn(204,48),hist=torch.randn(204,24),
            current=torch.randn(204,4,9),past=torch.randn(204,4,9),
            direct=torch.randn(204,4),valid=torch.ones(204,4,dtype=torch.bool))

    def test_exchange_only_one_component(self):
        f=self.items()
        f['valid'][::2,0]=False
        props=torch.randn(204,4,19)
        raw=plan(f,props,f['direct'])
        data=torch.randn(204),torch.randn(204,4)
        for mode in ('direct','act','site','both','tied'):
            r=combine(f,props,data,mode)
            act=r['act']
            self.assertEqual(int((act>0).sum()),64)
            self.assertFalse((act[::2]==1).any())
            if mode in ('act','direct'):
                self.assertTrue(torch.equal(raw['act']>0,act>0))
            if mode in ('site','direct'):
                both=(act>0)&(raw['act']>0)
                self.assertTrue(torch.equal(act[both],raw['act'][both]))
            if mode=='direct':
                self.assertTrue(torch.equal(raw['act'],act))

    def test_disjoint_weights_and_gradients(self):
        f=self.items()
        values=[]
        for arm in ('split','mlp'):
            m=Policy(arm,width=24,heads=3,depth=2)
            values.append(sum(p.numel() for p in m.parameters()))
            a,b=m(f)
            a.sum().backward()
            self.assertTrue(all(p.grad is None for p in m.action.parameters()))
            m.zero_grad(set_to_none=True)
            b.sum().backward()
            self.assertTrue(all(p.grad is None for p in m.select.parameters()))
            loss,_=objective(m,f,torch.randn(204,4),f['valid'])
            self.assertTrue(torch.isfinite(loss))
        self.assertEqual(values[0],values[1])

    def test_no_credit_for_unseen_and_true_horizon_effect(self):
        r=dict(features=self.items(),horizons=[1,2,4,8],base=torch.ones(4,204),
            cost=torch.zeros(4,4,204),choices=torch.arange(4)[:,None].expand(-1,204),
            seen=torch.ones(4,204,dtype=torch.bool))
        r['seen'][:,3]=False
        r['cost'][1,3]=8.
        early,ok=labels(r,'one')
        late,mask=labels(r,'split')
        self.assertFalse(mask[3].any())
        self.assertEqual(early[0,1],1.)
        self.assertEqual(late[0,1],-1.)
        self.assertLess(labels(r,'tail')[0][0,1],late[0,1])
