import tempfile
import unittest
from copy import copy
from pathlib import Path
import numpy as np

try:
    import scipy
    import torch
    from splatgain.real.sequence import Frame
    from splatgain.v3_learn import (Operator, Update, profile, rot, raster, composite,
                                    loss_at, edit, split, proposal)
    from splatgain.v3_learn_data import (guard, packet, SeedMap, packed, write, move,
                                       select, subset)
except ModuleNotFoundError as error:
    if error.name not in ('scipy','torch','cv2'):
        raise
    torch = None


def fixture(hw=40, n=25):
    h,w = hw,hw
    K = np.array([[90.,0.,w/2],[0.,90.,h/2],[0.,0.,1.]])
    def frame(i):
        T = np.eye(4)
        T[0,3] = .002*i
        rgb = np.random.default_rng(i).random((h,w,3)).astype(np.float32)
        z = np.full((h,w),1.,np.float32)
        z[:, :3] = 0 if not i else 1.3
        return Frame(str(i),float(i),K,T,rgb,z)
    a,b,c = [frame(i) for i in (0,8,16)]
    before = SeedMap(max_additions=3072)
    before.update(a)
    trial = copy(before)
    trial.update(b)
    x,y = packet(before,trial,b,a,sites=n,future=c)
    return trial,x,y


@unittest.skipIf(torch is None,'requires torch and scipy')
class JointTests(unittest.TestCase):
    def test_profile_matches_dense_and_gradients(self):
        torch.manual_seed(99)
        A,r,B,w,d = [torch.randn(*s,dtype=torch.float64) for s in
                     ((10,6),(10,),(10,2),(10,),(6,))]
        u = B.softmax(1)
        w,d = w.exp(),d.exp()
        W = torch.diag(w)
        K = A.T@W@A + torch.diag(d)
        P = W - W@A@torch.linalg.solve(K,A.T@W)
        b = (B*u).sum(1)
        x,g,joint = profile(A,r,B,w,d,u)
        torch.testing.assert_close(x,torch.linalg.solve(K,A.T@W@(r-b)))
        torch.testing.assert_close(g,B*(P@r)[:,None]-.5*B.square()*P.diag()[:,None])
        torch.testing.assert_close(joint,b@P@r-.5*b@P@b)
        args = tuple(v.requires_grad_() for v in [A,r,B,w,d,u])
        self.assertTrue(torch.autograd.gradcheck(profile, args, fast_mode=True))

    def test_projection_and_increment_gradients(self):
        _,x,_ = fixture(n=6)
        p = x['p'].double()
        v = {k:t.double() for k,t in x['cur'].items()}
        z = torch.zeros(len(p),13,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda d:raster(edit(p,d),v),
                                                (z,),fast_mode=True))
        a,b = split(p)
        torch.testing.assert_close((a[:,:3]+b[:,:3])/2,p[:,:3])
        torch.testing.assert_close((1-a[:,15].sigmoid())**2,1-p[:,15].sigmoid())

    def test_online_and_atomic_write(self):
        trial,x,_ = fixture()
        model = Operator(kind='geo',width=32,heads=4,depth=2)
        update = model(x,128)
        loss = loss_at(proposal(x,update), [(1,x['cur'])]).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(model.local.weight.grad).all())
        with torch.no_grad():
            update.logits.copy_(torch.nn.functional.one_hot(torch.arange(25)%4,4)*10)
        fingerprint = trial.fingerprint
        m,_,counts = write(trial,x,update)
        self.assertEqual(counts['drop'],6)
        self.assertEqual(counts['split'],6)
        self.assertNotEqual(fingerprint,m.fingerprint)
        self.assertEqual(fingerprint,trial.fingerprint)
        with self.assertRaises(ValueError):
            write(m,x,update)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'m.npz'
            m.save(path)
            self.assertEqual(SeedMap.load(path).fingerprint,m.fingerprint)

    def test_isolation(self):
        guard('2_xyz',True)
        guard('1_room',False)
        for s in ('1_xyz','1_desk','1_room','sealed','../2_xyz'):
            with self.assertRaises(ValueError):
                guard(s,True)
        _,x,later = fixture()
        self.assertSetEqual(set(x), {'p','ids','meta','cur','old'})
        ids = select(25,101)
        cut = subset(x,ids)
        net = Operator(kind='plain',width=32,heads=4,depth=1)
        y = net(cut,101).logits.detach()
        later['obs'].zero_()
        torch.testing.assert_close(y,net(cut,101).logits.detach())
        cut['old']['obs'].zero_()
        y = net(cut,101,'no_history').logits.detach()
        cut['old']['obs'].add_(5)
        torch.testing.assert_close(y,net(cut,101,'no_history').logits.detach())

    def test_bad_factorization_rejects_commit(self):
        trial,x,_ = fixture()
        d = torch.ones(6)
        d[0] = -1
        x0,_,_ = profile(torch.zeros(25,6),torch.zeros(25),torch.zeros(25,2),
                         torch.ones(25),d)
        self.assertFalse(torch.isfinite(x0).all())
        update = Operator(width=32,heads=4,depth=1)(x,128)
        update.pose = x0
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            write(trial,x,update)

    def test_training_replay_and_controls(self):
        from splatgain.v3_learn_fit import adam, corrupted, solve, unroll
        trial,x,y = fixture()
        teacher = adam(x,3)
        self.assertSetEqual(set(teacher), {'x','m','v','mid'})
        for name in ('analytic','adam','lm'):
            out = solve(x,name,3)
            copy,_,_ = write(trial,x,out)
            self.assertTrue(torch.isfinite(copy.field.center).all())
        net = Operator(kind='geo',width=32,depth=2,heads=4)
        state,label = corrupted(x,teacher,'wrong')
        objective,log,out = unroll(net,state,y,label,128,'no_future',2)
        objective.backward()
        self.assertTrue(torch.isfinite(log).all())
        self.assertTrue(torch.isfinite(net.memory.weight.grad).all())
        y['obs'].fill_(float('nan'))
        alt,_,_ = unroll(net,state,y,label,128,'no_future',2)
        torch.testing.assert_close(alt,objective)

    def test_no_camera_and_deterministic_packet_subset(self):
        trial,x,_ = fixture()
        z = subset(x,select(len(x['p']),76,.2))
        model = Operator(kind='geo',width=32,heads=4,depth=1)
        result = model(z,76,'no_camera')
        self.assertEqual(float(result.pose.detach().norm()),0.)
        y = subset(x,select(len(x['p']),76,.2))
        torch.testing.assert_close(z['ids'],y['ids'])

    def test_veto_never_creates_actions(self):
        from splatgain.v3_learn_fit import verify_action
        trial,x,_ = fixture()
        model = Operator(width=32,heads=4,depth=1)
        out = model(x,128)
        with torch.no_grad():
            safe,counts = verify_action(x,out,x['old'])
            a,b = out.logits.argmax(1),safe.logits.argmax(1)
            self.assertTrue(((a==b)|(b==0)).all())
            self.assertEqual(counts['requested']-counts['local_reject']-
                             counts['third_reject'],int((b!=0).sum()))
            self.assertTrue(torch.equal(out.delta,safe.delta))
