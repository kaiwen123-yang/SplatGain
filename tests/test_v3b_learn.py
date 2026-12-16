"""Local unit tests. These fixtures are not part of the RGB-D measurements."""
from types import SimpleNamespace
import unittest
import numpy as np

try:
    import torch
    import scipy
    from splatgain.v3b_learn import DelayedOperator,DelayBuffer,choose
    from splatgain.v3_learn_data import packed,packet,write
    from splatgain.seedmap import SeedMap
    from splatgain.real.sequence import Frame
    from experiments.v3b_learn_train import labels,objective
    from experiments.v3b_learn_run import lineage
except ModuleNotFoundError as e:
    if e.name not in ('torch','scipy','cv2','PIL'):
        raise
    torch = None


def frame(t,white=True):
    K = np.array([[40.,0.,7.5],[0.,40.,7.5],[0.,0.,1.]])
    return Frame(str(t),float(t),K,np.eye(4),np.full((16,16,3),float(white),np.float32),
                 np.ones((16,16),np.float32))


def controlled(white=False,waiting=True,action=1):
    model = SeedMap(max_additions=3072)
    model.update(frame(1,white))
    trial = SeedMap(max_additions=3072)
    trial.update(frame(1,white))
    trial.update(frame(2,white))
    x = packet(model,trial,frame(2,white),frame(1,white),sites=25)
    f = torch.zeros(25,4)
    f[:,0] = 1
    if not waiting:
        f[:,action] = 2
    d = torch.zeros(25,13)
    d[:,10:] = -6. if white else 4.
    out = SimpleNamespace(delta=d,pose=torch.zeros(6),logits=f,
                          gains=torch.ones(25,5),propagation=torch.tensor(-1.),
                          joint=torch.tensor(0.),defer=torch.full((25,),waiting),
                          pending=torch.full((25,),action),regret=torch.ones(25))
    state,g,info = write(trial,x,out,max_splits=16)
    ids = np.arange(len(trial.counts))
    new,next_id = lineage(ids,g,len(ids))
    buf = DelayBuffer()
    buf.record(ids,new,x,out,g,0)
    return trial,state,x,buf,new,next_id


@unittest.skipIf(torch is None,'requires torch, scipy and sensor dependencies')
class DelayedTests(unittest.TestCase):
    def test_delayed_witness_does_not_block_rollback(self):
        _,state,_,buf,ids,_=controlled()
        same,_,s=buf.review(state,ids,frame(3),0,witnesses=[])
        self.assertGreater(s['witness_blocked'],0)
        self.assertEqual(s['accepted'],0)
        self.assertIs(same,state)
        _,state,_,buf,ids,_=controlled()
        _,_,s=buf.review(state,ids,frame(3),0,witnesses=[frame(-2),frame(-1)])
        self.assertGreater(s['accepted'],0)
        _,state,_,buf,ids,_=controlled(True,False,3)
        _,_,s=buf.review(state,ids,frame(3),0,witnesses=[])
        self.assertGreater(s['undone_splits'],0)
        _,state,_,buf,ids,_=controlled()
        with self.assertRaises(ValueError):
            buf.review(state,ids,frame(3),0,witnesses=[frame(-1),frame(2)])

    def test_defer_followed_by_commit(self):
        raw,state,x,buf,ids,_ = controlled()
        self.assertEqual(raw.fingerprint,state.fingerprint)
        after,_,s = buf.review(state,ids,frame(3),0)
        self.assertGreater(s['accepted'],0)
        self.assertNotEqual(state.fingerprint,after.fingerprint)
        again,_,stats = buf.review(after,ids,frame(4),0)
        self.assertIs(again,after)
        self.assertEqual(stats['pending'],0)

    def test_epoch_and_stale_parameter_guard(self):
        raw,state,x,buf,ids,_ = controlled()
        same,_,info = buf.review(state,ids,frame(3),1)
        self.assertIs(same,state)
        self.assertEqual(info['stale'],25)
        raw,state,x,buf,ids,_ = controlled()
        state.field.rgb[x['ids']] += .01
        same,_,info = buf.review(state,ids,frame(3),0)
        self.assertEqual(info['stale'],25)
        self.assertIs(same,state)

    def test_rollback_retires_the_correct_child(self):
        raw,state,x,buf,ids,next_id = controlled(True,False,3)
        after,gather,s = buf.review(state,ids,frame(3),0)
        self.assertGreater(s['undone_splits'],0)
        restored,last = lineage(ids,gather,next_id)
        self.assertEqual(last,next_id)
        self.assertEqual(len(after.counts),len(ids)-s['undone_splits'])
        self.assertTrue(np.all(np.isin(np.arange(len(raw.counts)),restored)))
        self.assertEqual(len(np.unique(restored)),len(restored))

    def test_causal_arguments_and_gradients(self):
        _,_,x,_,_,_ = controlled()
        torch.manual_seed(11)
        m = DelayedOperator(dict(kind='geo',width=32,heads=4,depth=1))
        with self.assertRaises(ValueError):
            m(dict(x,future=x['cur']),128)
        before = m(x,128)
        views = [dict(x['cur'],obs=x['cur']['obs'].clone()) for _ in range(3)]
        views[2]['obs'][...,3] += .1
        after = m(x,128)
        torch.testing.assert_close(before.logits,after.logits)
        target,wait,harm,known,tail = labels(x,after,views)
        self.assertTrue(torch.isfinite(target).all())
        self.assertTrue(tail.any())
        loss = torch.nn.functional.smooth_l1_loss(after.prediction,torch.cat((target,wait,harm),1))
        loss.backward()
        self.assertTrue(torch.isfinite(m.calibrate[-1].weight.grad).all())

    def test_unknown_is_not_negative_supervision(self):
        _,_,x,_,_,_ = controlled()
        m = DelayedOperator(dict(kind='plain',width=32,heads=4,depth=1))
        v = dict(x['cur'],inside=x['cur']['inside']*0)
        result = m(x,128)
        y,w,h,a,b = labels(x,result,[v,v,v])
        self.assertFalse((a|b).any())
        self.assertEqual(float(y.abs().sum()+w.abs().sum()+h.abs().sum()),0.)

    def test_no_history_cannot_see_an_old_image(self):
        _,_,x,_,_,_ = controlled()
        m = DelayedOperator(dict(kind='mlp',width=32,heads=4,depth=1))
        a = m(x,128,'no_history')
        x['old']['obs'].add_(1.)
        b = m(x,128,'no_history')
        torch.testing.assert_close(a.logits,b.logits)
        self.assertEqual(len(a.defer),25)


class CalibrationTests(unittest.TestCase):
    def test_estimates_precede_the_label(self):
        from experiments.v3b_learn_calibrate import forecasts
        records = [dict(scene='x',seed='11',index=str(i),valid='1',ids_sha=str(i),
                        camera_hat='.5',camera_true='-1') for i in (32,72,112)]
        training = [dict(camera_hat='1',camera_true='1'),dict(camera_hat='0',camera_true='0')]
        prior = forecasts(records,training)
        records[1]['camera_true']='80'
        later = forecasts(records,training)
        for before,after in zip(prior,later,strict=True):
            if before['index']<=72:
                self.assertEqual(before['score'],after['score'])
                self.assertEqual(before['accept'],after['accept'])
            self.assertLess(before['prior_last'],before['index'])
        self.assertNotEqual(prior[-1]['score'],later[-1]['score'])

    def test_unavailable_label_rejected(self):
        from experiments.v3b_learn_calibrate import forecasts
        rows = [dict(scene='x',seed='11',index=str(i),valid='1',ids_sha=str(i),
                     camera_hat='.5',camera_true='1') for i in (32,56)]
        with self.assertRaisesRegex(ValueError,'not yet observable'):
            forecasts(rows,[])
