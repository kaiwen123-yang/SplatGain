import json
import unittest
import numpy as np

from splatgain.real.sequence import Frame
from splatgain.v3.metrics import image_scores, motion_scores, pool, timing


class Scores(unittest.TestCase):
    def test_missing_reference_at_start(self):
        from experiments.v3_bench import reference_transform
        packets = [(i, i, '') for i in range(41)]
        ref = {i: np.eye(4) for i in (2, 39, 40)}
        pred = {i: np.eye(4) for i in (0, 39, 40)}
        pred[40][0, 3] = 3.
        self.assertEqual(reference_transform(packets, ref, None)[0], 2)
        i, alignment = reference_transform(packets, ref, pred)
        self.assertEqual(i, 40)
        np.testing.assert_allclose(alignment @ ref[i], pred[i])

    def test_missing_invalid_and_edge(self):
        rgb = np.zeros((12, 12, 3), np.float32)
        z = np.ones((12, 12))
        z[0, 0] = 0
        z[6:, :] = 2
        pred = z.copy()
        pred[0, 1:5] = [0., np.inf, .75, 1.3]
        q = Frame('q', 0, np.eye(3), np.eye(4), rgb, z)
        values = image_scores(pred, rgb, q)
        self.assertEqual([values[k] for k in ('valid', 'hit', 'miss', 'near', 'far', 'ok2')],
                         [143, 141, 2, 1, 1, 139])
        self.assertEqual(values['ssim'], 1.)
        self.assertEqual(values['edge2'], values['edge'])
        row = pool([dict(status='ok', points=2, **values), dict(status='missing_reference')])
        self.assertEqual((row['queries'], row['scored']), (2, 1))
        self.assertAlmostEqual(row['hit_l1_cm'], 55/141)
        self.assertAlmostEqual(row['l1_miss1m_cm'], 255/143)

    def test_full_frame_support_and_latency(self):
        x = np.ones((16, 16, 3), np.float32)
        z = np.zeros((16, 16))
        z[0] = 1
        q = Frame('q', 0, np.eye(3), np.eye(4), x, z)
        r = pool([dict(status='ok', points=2, **image_scores(z, x*.5, q))])
        self.assertAlmostEqual(r['psnr_db'], 10*np.log10(4))
        self.assertEqual(r['edge2_pct'], '')
        self.assertEqual(r['lpips_squeeze'], '')
        self.assertAlmostEqual(timing([1, 2, 3])['p99_ms'], 2.98)
        with self.assertRaises(ValueError):
            timing([1, -2])

    def test_lost_and_recovered(self):
        rows = [dict(rgb_time=t, status='ok', T_wc=json.dumps(np.eye(4).tolist()) if good else '')
                for t, good in enumerate([True, False, False, True, False])]
        r = motion_scores(rows, {0.: np.eye(4), 3.: np.eye(4)})
        self.assertEqual((r['failed'], r['loss_episodes'], r['recovered'], r['recovery_pct']), (3, 2, 1, 50.))
        self.assertEqual(r['first_rmse_deg'], 0.)
        self.assertEqual(r['ate_rmse_m'], 0.)
