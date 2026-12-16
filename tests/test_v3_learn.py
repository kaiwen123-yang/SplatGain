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

    def test_complete_sensor_schedule_without_reference_assets(self):
        import csv
        import json
        from splatgain.v3_learn_data import sensor_stream
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root/'rgbd_dataset_freiburg2_xyz'
            scene.mkdir()
            # Deliberately omit the held image, every unused image and all
            # ground truth. The learner may only decode keyframe RGB-D.
            for channel in ('rgb','depth'):
                lines = []
                for i in range(41):
                    name = f'{channel}_{i}.npy'
                    lines.append(f'{i}.0 {name}\n')
                    if i%8==0:
                        image = (np.ones((40,40,3),np.uint8) if channel=='rgb'
                                 else 5000*np.ones((40,40),np.uint16))
                        np.save(scene/name,image)
                (scene/f'{channel}.txt').write_text(''.join(lines))
            track = root/'track.csv'
            cols = ('index','rgb_time','depth_time','T_wc')
            with track.open('w',newline='') as f:
                w = csv.writer(f)
                w.writerow(cols)
                for i in range(41):
                    if i!=39:
                        w.writerow((i,i,i,'' if i==24 else json.dumps(np.eye(4).tolist())))
            frames = list(sensor_stream(root,'2_xyz',track,train=True))
            self.assertEqual([i for i,_ in frames],[0,8,16,24,32,40])
            self.assertIsNone(frames[3][1])
            with track.open('a',newline='') as f:
                csv.writer(f).writerow((39,39,39,''))
            with self.assertRaisesRegex(ValueError,'trailing track'):
                list(sensor_stream(root,'2_xyz',track,train=True))

    def test_split_overflow_edits_the_parent(self):
        trial,x,_ = fixture()
        out = Operator(width=32,heads=4,depth=1)(x,128)
        out.logits = torch.zeros_like(out.logits)
        out.logits[:,3] = 1.
        no_split,_,stats = write(trial,x,out,max_splits=0)
        self.assertEqual((len(no_split.counts),stats['edited'],stats['split']),
                         (len(trial.counts),25,0))
        three,_,stats = write(trial,x,out,max_splits=3)
        self.assertEqual((len(three.counts),stats['edited'],stats['split']),
                         (len(trial.counts)+3,22,3))

    def test_frozen_prefix_suffix_match_full_raster_for_tiny_map(self):
        from splatgain.anisotropic import Gaussians, Rigid, Pinhole, render
        from splatgain.v3_learn_data import visibility
        # Four overlapping splats with a depth tie. Every other contributor
        # fits in the nearest-neighbour stencil for each active splat.
        n = 4
        field = Gaussians(torch.arange(n),
            torch.tensor([[-.01,0.,1.],[.018,.01,1.],[0.,-.012,1.1],[0.,0.,.9]]),
            torch.eye(3).repeat(n,1,1),torch.log(torch.tensor([[.03,.02,.01]]).repeat(n,1)),
            torch.tensor([1.,-.3,.25,.9]),torch.arange(12).float().reshape(n,3)/12.)
        K = np.array([[40.,0.,3.5],[0.,40.,3.5],[0.,0.,1.]])
        frame = Frame('1',1.,K,np.eye(4),np.zeros((8,8,3)),np.ones((8,8)))
        truth = render(field,Rigid(torch.eye(3),torch.zeros(3)),Pinhole(8,8,40.,40.,3.5,3.5),
                       background=(0.,0.,0.))
        expected = torch.cat((truth.rgb,truth.depth_moment[...,None],truth.opacity[...,None]),-1)
        p = packed(field)
        v = visibility(p,np.arange(n),frame)
        actual,_ = composite(p,v)
        u,y = v['uv'].long().unbind(-1)
        torch.testing.assert_close(actual,expected[y,u],atol=1e-6,rtol=1e-5)

    def test_untrained_recurrent_projection_is_not_used(self):
        from experiments.v3_learn_eval import load
        from splatgain.v3_learn_fit import unroll
        _,x,y = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.pt'
            for steps,route,eligible in ((1,'full',False),(2,'full',True),
                                         (2,'no_history',False)):
                net = Operator(width=32,heads=4,depth=1)
                loss,_,_ = unroll(net,x,y,torch.zeros(25,13),128,route,steps)
                loss.backward()
                self.assertEqual(net.memory.weight.grad is not None,eligible)
                torch.save(dict(model=net.state_dict(),network=net.config,
                                complete=True,scenes=['2_xyz'],route=route,
                                unroll=steps,tokens=128),path)
                loaded,_,_ = load(path,'cpu')
                self.assertEqual(loaded.trained_recurrence,eligible)
