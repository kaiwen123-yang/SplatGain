import unittest
import numpy as np

try:
    import torch
    from splatgain.v3ac_support import feasible,enclosure,pyramid,observe,fade
    from splatgain.v3x_compact import pack,unpack
except ImportError:
    torch = None


@unittest.skipIf(torch is None,"PyTorch required")
class CameraSet(unittest.TestCase):
    def setUp(self):
        self.K = torch.tensor([[130.,0.,80.],[0.,190.,56.],[0.,0.,1.]],dtype=torch.double)

    def test_exact_rotation_remains_inside_nonuniform_camera_support(self):
        g = torch.Generator().manual_seed(187)
        def noise(*shape):
            return torch.randn(*shape,generator=g,dtype=torch.double)
        for slack in (0.,.75):
            H = noise(6,6)
            S = H.T@H+torch.eye(6)*2
            t = noise(6)
            c = torch.linalg.solve(S,t)
            E = feasible(S,t,slack)
            # Unit directions include a nonzero v × omega term and an arbitrary 3-D ball.
            raw = noise(2048,6)
            vec = raw/raw.norm(dim=1,keepdim=True)
            motion = c+torch.linalg.solve_triangular(torch.linalg.cholesky(S).T,vec.T,upper=True).T*(c@t+slack).sqrt()
            p = noise(len(raw),3)*.4
            p[:,2] += 3.3
            radius = .02*noise(len(raw)).abs()
            delta = noise(len(raw),3)
            delta *= radius[:,None]/delta.norm(dim=1,keepdim=True)
            r = motion[:,3:]*.02
            a = r.norm(dim=1,keepdim=True)
            k = r/a
            v = p+delta-.04*motion[:,:3]
            actual = v*a.cos()-torch.cross(k,v,dim=1)*a.sin()+k*(k*v).sum(1,keepdim=True)*(1-a.cos())
            xy = actual[:,:2]/actual[:,2:]*self.K.diagonal()[:2]+self.K[:2,2]
            (center,span,lo,hi,ok), = enclosure(p,self.K,E,[radius])
            self.assertTrue(ok.all())
            self.assertTrue(((actual[:,2]>=lo)&(actual[:,2]<=hi)).all())
            self.assertTrue(((xy-center).abs()<=span).all())
            self.assertTrue((motion[:,:3].norm(dim=1)*.04<=E.translation).all())
            self.assertTrue((a<=E.angle).all())

    def test_offscreen_hole_and_occlusion_abstain(self):
        p = torch.tensor([[0.,0.,2.],[0.,0.,2.],[-1.22,0.,2.]],dtype=torch.double)
        bound = feasible(torch.eye(6),torch.zeros(6))
        d = torch.full((120,160),3.)
        def result():
            box, = enclosure(p,self.K,bound,[torch.tensor([0.,.015,.12])])
            return observe(pyramid(d),*box,.1)[0].tolist()
        self.assertEqual(result(),[True,True,False])
        d[57,80] = 0.
        self.assertEqual(result(),[True,False,False])
        d[56,80] = 1.
        self.assertEqual(result(),[False,False,False])

    def test_wrong_or_uncertain_camera(self):
        with self.assertRaises(ValueError):
            feasible(torch.eye(6),torch.zeros(6),-1.)
        with self.assertRaises(RuntimeError):
            feasible(torch.zeros(6,6),torch.zeros(6))
        E = feasible(torch.eye(6),torch.zeros(6),1.e7)
        p = torch.tensor([[.02,.3,1.]])
        box, = enclosure(p,self.K,E,[0.])
        self.assertFalse(observe(pyramid(torch.ones(120,160)*5.),*box,.05)[0].any())

    def test_alpha_only(self):
        data = np.zeros((5,14),"f")
        data[:,3],data[:,7:10],data[:,10:] = 1.,.2,.73
        data[:,0] = np.arange(5)
        s = pack(data)
        self.assertEqual(s,fade(s,np.zeros(5,bool)))
        mask = np.array([1,0,1,0,0],bool)
        a = fade(s,mask)
        self.assertEqual(len(s),len(a))
        self.assertEqual([i for i,(x,y) in enumerate(zip(s[:-32],a[:-32])) if x!=y],[52,84])
        self.assertEqual(int((unpack(a)[:,10]==0).sum()),2)
        with self.assertRaises(ValueError):
            fade(s,np.ones(6,bool))
