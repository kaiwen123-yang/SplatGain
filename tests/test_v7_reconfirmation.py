import torch
import unittest
from splatgain.v7_reconfirmation import preferences,balanced_shift


class Confirmation(unittest.TestCase):
    def test_same_dose(self):
        torch.manual_seed(3935)
        label=torch.randint(1,5,(4700,))
        alpha=torch.randint(0,120,(4700,))
        on=torch.randint(0,2,(4700,))
        swap=balanced_shift(on,label,alpha)
        self.assertGreater(int((swap!=on).sum()),100)
        torch.testing.assert_close(torch.bincount((256*label+alpha)[on.bool()],minlength=1280),
                 torch.bincount((256*label+alpha)[swap.bool()],minlength=1280))

    def test_conflict(self):
        a=torch.zeros(3,2,18)
        a[:,:,0]=3.
        a[:,:,14]=4.
        a[0,1,15]=5.
        a[1,1,1]=8.
        labels=torch.arange(3)+1
        values=preferences(a,labels,labels+100)
        self.assertEqual(values["joint"].tolist(),[0.,0.,1.])
        self.assertEqual(values["pooled"].tolist(),[1.,0.,1.])
        for v in values.values():
            self.assertTrue(v.isfinite().all()and 0.<=v.min()and v.max()<=1.)


if __name__=="__main__":
    unittest.main()
