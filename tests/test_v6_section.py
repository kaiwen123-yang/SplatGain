import unittest
import numpy as np
import torch
from splatgain.v6_section import sections,restrict


class Narrow(unittest.TestCase):
    def test_only_two_behind(self):
        image=torch.ones(1,31,31)
        image[0,15,12]=2.
        self.assertEqual(int(sections(image,3)[0,15,15]),0)
        image[0,15,18]=1.25
        self.assertEqual(int(sections(image,3)[0,15,15]),1)
        image[0,15,12]=0.
        self.assertEqual(int(sections(image,3)[0,15,15]),0)
        image[0,15,28]=2.
        image[0,15,3]=2.
        self.assertFalse(sections(image,3)[:,:,:3].any())

    def test_counterfactual_volume(self):
        g=torch.ones(5,14)
        s=torch.zeros(5,10)
        s[1,2]=s[1,6]=3.
        p=restrict(g,s,1.3)
        e=restrict(g,s,1.3,False)
        self.assertLess(float(p[1,7]),float(e[1,7]))
        torch.testing.assert_close(p[:,7:10].prod(1),e[:,7:10].prod(1))
        p[1,7]=1.
        torch.testing.assert_close(p,g)

    @unittest.skipUnless(torch.cuda.is_available(),"needs CUDA")
    def test_confirmation(self):
        from splatgain.v6_section import sample
        z=np.full((7,19,19),10000,dtype="u2")
        T=np.repeat(np.eye(4)[None],7,axis=0)
        c=np.full((*z.shape,3),120,dtype="u1")
        z[0,9,9]=5000
        a,d=sample(c,z,[100.,100.,9.,9.],T)
        self.assertEqual(len(a)+np.count_nonzero(d),0)
        z[:,9,9]=5000
        a,d=sample(c,z,[100.,100.,9.,9.],T)
        self.assertEqual(len(a),1)
        self.assertEqual(np.count_nonzero(d),14)
        self.assertAlmostEqual(float(a[0,2]),1.)
        # Repeating the same camera is insufficient for the stricter path.
        a,d=sample(c,z,[10.,10.,9.,9.],T,confirm=2)
        self.assertEqual(len(a)+np.count_nonzero(d),0)
        T[:,0,3]=np.arange(7)*.021
        a,d=sample(c,z,[10.,10.,9.,9.],T,confirm=2)
        self.assertGreater(len(a),0)
        self.assertGreater(np.count_nonzero(d),0)
