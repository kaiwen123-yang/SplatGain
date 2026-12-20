"""A real-source edit cannot be retracted across an incompatible write."""
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch
    from experiments.v3i_learn_stream import Ledger
    from experiments.v3i_learn_hard import action
    from experiments.v3i_learn_hard_report import verify
except ModuleNotFoundError as exc:
    if exc.name not in ('torch','scipy','cv2','PIL'):
        raise
    torch = None


@unittest.skipIf(torch is None, 'requires torch and sensor dependencies')
class StreamTests(unittest.TestCase):
    def test_retraction_is_exact_and_one_time(self):
        center = torch.tensor([[0., 0., 1.], [0., .1, 1.]])
        rgb = torch.tensor([[.5, .2, .9], [.6, .3, .8]])
        def model(c, r, counts):
            return SimpleNamespace(field=SimpleNamespace(center=c, rgb=r), counts=np.array(counts))
        old = model(center, rgb, [1,1])
        cur = model(center+torch.tensor([[0.,0.,0.],[.01,0.,0.]]),
                    rgb+torch.tensor([[0.,0.,0.],[0.,0.,.03]]), [1,2])
        uid = np.array([9, 27])
        ledger = Ledger()
        ledger.record(old, cur, np.array([1]), uid, 28)
        def packet(m):
            return dict(ids=torch.tensor([0, 1]),
                        p=torch.cat((m.field.center, torch.zeros(2,13), m.field.rgb), 1))
        x = packet(cur)
        rev = ledger.revisions(cur, uid, x)
        self.assertEqual(rev[:, 9].tolist(), [0., 1.])
        self.assertEqual(rev[:, 11].tolist(), [0., .5])
        later = dict(x, p=x['p'].clone())
        later['p'][1, 16] += .005
        self.assertFalse(ledger.revisions(cur, uid, later)[:, 9].any())
        decision = SimpleNamespace(revoke=torch.tensor([False, True]))
        self.assertRaises(ValueError, ledger.restore, cur, uid, uid, x, decision)
        restored = model(center[1:].clone(), rgb[1:].clone(), [2])
        ledger.restore(restored, uid, uid[1:], x, decision)
        self.assertEqual(restored.counts.tolist(), [1])
        self.assertRaises(ValueError, ledger.restore, restored, uid, uid[1:], x, decision)

    def test_retraction_never_competes_with_split_quota(self):
        logits = torch.zeros(21, 4)
        logits[:, 3] = 1.
        logits[5, 1] = 2.
        plan = dict(logits=logits, points=torch.zeros(21,19),
                    revoke=torch.arange(21)==5, defer=torch.zeros(21,dtype=torch.bool))
        acts = action(plan)
        self.assertEqual(int((acts==3).sum()), 16)
        self.assertEqual(int(acts[5]), 1)
        plan['defer'][5] = True
        self.assertRaises(ValueError, action, plan)

    def test_public_hard_coverage(self):
        import csv
        from pathlib import Path
        folder = Path(__file__).resolve().parents[1]/'results'/'v3i'/'learn'
        for scene, n in [('desk',14), ('xyz',19)]:
            with (folder/f'{scene}.csv').open() as f:
                rows = list(csv.DictReader(f))
            verify(rows, n)
            self.assertRaises(ValueError, verify, rows[:-1], n)
            self.assertRaises(ValueError, verify, rows[1:]+rows[-1:], n)


if __name__ == '__main__':
    unittest.main()
