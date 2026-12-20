"""Check hard split quotas, exact full-family undo and paired receipts."""
import unittest
from pathlib import Path

from experiments.v3h_learn_depth_report import read, summaries, validate

try:
    import torch
    from experiments.v3h_learn_depth_score import gate, rollback
    from splatgain.seedmap import SeedMap
    from splatgain.v3_learn_data import packed
    from splatgain.real.sequence import Frame
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name not in ('torch', 'scipy', 'cv2', 'PIL'):
        raise
    torch = None


class DepthTests(unittest.TestCase):
    def test_paired_support_and_previous_receipts(self):
        folder = Path(__file__).resolve().parents[1]/'results'/'v3h'
        reference = read(folder/'hard_detail.csv')
        for d in (6, 12, 24):
            rows = read(folder/'learn'/f'depth{d}.csv')
            validate(rows, reference, d)
            self.assertEqual(len(list(summaries(rows, d))), 14)
            self.assertRaises(ValueError, validate, rows[:-1], reference, d)
            self.assertRaises(ValueError, validate, rows[:-1]+rows[:1], reference, d)
            self.assertRaises(ValueError, validate, rows[:-1]+[dict(rows[-1], valid='0')], reference, d)
        six = read(folder/'learn'/'depth6.csv')
        self.assertRaises(ValueError, validate, six[1:]+[dict(six[0], gain_sum='0')], reference, 6)

    @unittest.skipIf(torch is None, 'requires torch and sensor dependencies')
    def test_proposal_quota_and_whole_family_rollback(self):
        model = SeedMap(max_additions=3072)
        K = np.array([[40., 0., 7.5], [0., 40., 7.5], [0., 0., 1.]])
        model.update(Frame('1', 1., K, np.eye(4), np.zeros((16, 16, 3), np.float32),
                           np.ones((16, 16), np.float32)))
        p = packed(model.field)
        ids = torch.arange(21).flip(0)
        x = dict(ids=ids, p=p[ids], meta=torch.zeros(21, 3), cur=dict(T=torch.eye(4)))
        logits = torch.zeros(21, 4)
        logits[:, 3] = 1.
        logits[0, 2] = 2.
        rec = dict(logits=logits, delta=torch.ones(21, 13), pose=torch.zeros(6),
                   defer=torch.zeros(21, dtype=torch.bool))
        values, act = gate(x, rec)
        self.assertEqual(act.tolist(), [2]+[3]*16+[1]*4)
        edited, restored, counts = rollback(model, x, values, act)
        self.assertEqual(counts['split'], 16)
        self.assertEqual(len(edited)-len(restored), 16)
        self.assertTrue(torch.equal(restored[4:20], p[4:20]))
        self.assertTrue(torch.equal(restored[:4], values[-4:].flip(0)))
        self.assertTrue(torch.equal(p, packed(model.field)))
        rec['defer'][1] = True
        self.assertRaises(ValueError, gate, x, rec)


if __name__ == '__main__':
    unittest.main()
