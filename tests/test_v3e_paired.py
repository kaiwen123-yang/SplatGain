import unittest
import numpy as np
from experiments.v3e_paired import check_events, support, readouts, compare, aggregate, color, supported


class PairedReadout(unittest.TestCase):
    def test_paired_indoor_readouts(self):
        import csv
        from pathlib import Path
        from experiments.v3e_rules import decompose
        root = Path(__file__).resolve().parents[1]/'results/v3e'

        def load(name):
            with (root/name).open() as f:
                return list(csv.DictReader(f))

        records = load('geometry.csv')
        self.assertEqual(len(records), 84)
        for a, b in zip(decompose(records), load('rules.csv'), strict=True):
            self.assertEqual({k: str(v) for k, v in a.items()}, b)
        for method in {r['rule'] for r in records}:
            sg, go = [r for r in records if r['rule'] == method and r['section'] == 'all']
            self.assertEqual((sg['arm'], go['arm']), ('sg', 'go'))
            self.assertEqual(sg['common'], go['common'])
            for row in (sg, go):
                self.assertEqual((int(row['valid']), int(row['views'])), (192565612, 1275))
                self.assertAlmostEqual(sum(float(row[k+'_pct']) for k in
                                           ('ok10', 'close', 'distant', 'miss')), 100)
                self.assertEqual(sum(int(row[k+'_valid']) for k in
                                     ('near', 'middle', 'far')), int(row['valid']))
            self.assertAlmostEqual(float(sg['ok10_pct'])-float(go['ok10_pct']),
                                   float(sg['exclusive10_pct'])-float(go['exclusive10_pct']))
        for r in load('wins.csv'):
            self.assertEqual(sum(int(r[k]) for k in ['sg_higher10', 'go_higher10', 'tie10']), 1275)
        for r in load('regions.csv'):
            self.assertEqual(int(r['views']), 90 if r['lap'] == '0' else 30)

    def test_readout_change_in_both_orders(self):
        from experiments.v3e_rules import changes, decompose
        result = changes(4, 0, 1, -7, -9)
        self.assertEqual(result['aggregation_change'], -5)
        self.assertEqual(result['intersection_change'], -6)
        self.assertEqual(result['renderer_remainder'], -2)
        with self.assertRaises(ValueError):
            list(decompose([]))

    def test_sealed_processes(self):
        import csv
        from pathlib import Path
        src = Path(__file__).resolve().parents[1]/'results/v3e/process.csv'
        with src.open() as f:
            sg, go = csv.DictReader(f)
        self.assertEqual([sg['arm'], go['arm']], ['sg', 'go'])
        for row, points, width in [(sg, 9029850, 17), (go, 1877764, 62)]:
            self.assertEqual(int(row['integrations']), 3827)
            self.assertEqual(int(row['points']), points)
            header = float(row['ply_mib'])*2**20 - points*4*width
            self.assertTrue(0 < header < 4096)
            for key in ('wall_interval_s', 'monotonic_s', 'rss_mib', 'gpu_delta_mib'):
                self.assertGreater(float(row[key]), 0)
        self.assertLess(float(go['monotonic_s']), float(go['program_reported_s']))
        self.assertGreater(float(go['wall_interval_s']), float(go['program_reported_s']))

    def test_pooled_quantile_precision_and_overflow(self):
        from experiments.v3e_measure import histogram, quantile, FRAMES, SECTIONS
        vals = np.array([.00121, .13158, .25295, .83319, 1.73213])
        hist = histogram(vals[:2]) + histogram(vals[2:])
        for pct in [50, 95]:
            self.assertLess(abs(quantile(hist, pct)-100*np.percentile(vals, pct)), .01)
        self.assertIsNone(quantile(histogram(np.array([6.])), 95))
        self.assertEqual(len(FRAMES), 1275)
        self.assertEqual([i for _, lo, hi in SECTIONS[1:] for i in FRAMES if lo <= i < hi],
                         list(FRAMES))

    def test_no_trailing_or_substituted_integrations(self):
        args = [[10, 20], [(10, 10), (20, 20)], [(10, 1), (20, 2)], [10, 20], [15]]
        self.assertEqual(check_events(*args), 2)
        for i, wrong in enumerate(([10, 10], [(10, 10), (20, 15)], [(10, 1)], [20, 10], [10])):
            bad = args.copy()
            bad[i] = wrong
            with self.assertRaises(ValueError):
                check_events(*bad)

    def test_masking_misses_and_different_support(self):
        z = np.array([[299, 300, 2000, 4000, 8000, 8001]], dtype='u2')
        ctx = support(z)
        sg = np.array([[0., .3, 1.6, 0., 10., 0.]])
        go = np.array([[0., 0., 2., 4., 8., 0.]])
        r, errors = compare(ctx, sg, go)
        self.assertEqual(r['sg']['common'], 2)
        self.assertEqual(r['sg']['valid'], 4)
        self.assertEqual(r['sg']['near'], 2)
        self.assertEqual(r['sg']['edge'], 4)
        self.assertEqual(len(errors['go']), 3)
        self.assertEqual(r['go']['exclusive10'], 3)
        self.assertEqual(r['sg']['exclusive10'], 1)
        self.assertEqual([r['sg'][k] for k in ['ok10', 'miss', 'close', 'distant']], [1]*4)
        stats = aggregate([r['sg']])
        self.assertAlmostEqual(stats['mae_cm'], 80.)
        self.assertAlmostEqual(stats['common_cm'], 120.)
        self.assertAlmostEqual(stats['capped_cm'], 60.)
        with self.assertRaises(ValueError):
            compare(ctx, sg[:, :3], go)

    def test_pixel_weighted_not_mean_of_means(self):
        a = np.ones((1, 3))
        r, _ = compare(support(np.array([[1000, 0, 0]], 'u2')), a, a)
        s, _ = compare(support(np.array([[2000]*3], 'u2')), 0*a, a)
        self.assertEqual(aggregate([r['sg'], s['sg']])['ok10_pct'], 25)
        self.assertIsNone(aggregate([s['sg']])['mae_cm'])
        self.assertIsNone(aggregate([s['sg']])['edge2_pct'])
        images = [dict(sse=sse, channels=3, ssim=.75, lpips=.5) for sse in (0, 6)]
        self.assertAlmostEqual(color(images)['psnr'], 20*np.log10(255))

    def test_weighted_and_hard_depth_differ(self):
        # A single layer at 2 m with opacity 0.6 gives raw mass 1.2 m.
        a = np.array([[2., 0.], [1.2, .8], [1.5, 0.], [.6, .4], [2.5, 0.]])[:, None]
        d = readouts(a)
        self.assertEqual(d['first_center'][0, 0], 2.)
        self.assertEqual(d['mean_center'][0, 0], 2.)
        self.assertEqual(d['sum_center'][0, 0], 1.2)
        self.assertEqual(d['sum_plane'][0, 0], 1.5)
        self.assertTrue(all(v[0, 1] == 0 for v in d.values()))
        self.assertTrue(np.array_equal(supported(a[1], a[3]), d['sum_center']))
        a[3, 0, 1] = .6
        with self.assertRaises(ValueError):
            readouts(a)
