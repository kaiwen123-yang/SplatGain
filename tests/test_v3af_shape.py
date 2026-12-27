import unittest
import numpy as np

from splatgain.v3af_shape import paired, scaled, triples, warp


class Silhouette(unittest.TestCase):
    def test_foreground_band_is_not_a_rod(self):
        z = np.full((17, 17), 3.)
        z[:, 8] = 1.
        ctx = triples(z, 3)
        self.assertEqual(paired(ctx, z)["three_shape"], 17)
        band = z.copy()
        band[:, 5:12] = 1.
        r = paired(ctx, band)
        self.assertEqual((r["three_shape"], r["center"], r["center_only"]), (0, 17, 17))

    def test_shift_is_shared_and_never_wraps(self):
        z = np.full((13, 17), 3.)
        z[:, 3] = 1.
        ctx = triples(z, 3)
        r = paired(ctx, np.roll(z, 2, axis=1))
        self.assertEqual((r["three_shape"], r["three_shift2"]), (0, 13))
        r = paired(ctx, np.roll(z, -1, axis=1))
        self.assertEqual(r["three_shift2"], 0)
        with self.assertRaises(ValueError):
            paired(ctx, z*np.nan)

    def test_diagonal_or_horizontal_is_one_center(self):
        z = np.full((17, 17), 3.)
        z[8, 8] = 1.
        ctx = triples(z, 3)
        self.assertEqual((len(ctx.centers), len(ctx.pivots)), (4, 1))
        r = paired(ctx, z)
        self.assertEqual(r["three_depth"], 1)
        z[8, 5] = 0.
        self.assertEqual(paired(ctx, z)["three_shape"], 1)

    def test_correct_depth_is_not_enough(self):
        z = np.full((9, 9), 1.14)
        z[4, 4] = 1.
        r = paired(triples(z, 3), np.full_like(z, 1.07))
        self.assertEqual((r["three_depth"], r["three_shape"]), (1, 0))

    def test_positive_but_out_of_range_is_only_a_legacy_hit(self):
        from splatgain.v3z_edges import support, evaluate
        z = np.full((17,17),1.)
        z[8,8] = .3148
        grid = triples(z,3)
        for depth, head, outside in ((.29982921,0,1),(.300,1,0),(.199,0,0),(.0,0,0)):
            pred = z.copy()
            pred[8,8] = depth
            counts = paired(grid,pred,relaxed=False)
            old = evaluate(z,pred,support(z))
            self.assertEqual((counts["center"],counts["center_outside"]),(head,outside))
            self.assertEqual(counts["three_shape"],head)
            self.assertEqual(old["r3_ok10"],head+outside)

    def test_upper_bound_is_checked_on_both_flanks(self):
        z = np.full((17,17),7.98)
        z[8,8] = 7.5
        grid = triples(z,3)
        for depth, hit in ((8.,1),(8.04,0)):
            pred = np.full_like(z,depth)
            pred[8,8] = 7.5
            counts = paired(grid,pred,relaxed=False)
            self.assertEqual(counts["center_outside"],0)
            self.assertEqual(counts["three_shape"],hit)

    def test_empty_mask_and_calibration(self):
        z = np.full((17, 17), 2.)
        self.assertEqual(paired(triples(z, 3), z)["centers"], 0)
        z[:, 4] = 1.
        self.assertTrue(np.array_equal(warp(z, np.eye(4), np.eye(3)), z))
        self.assertTrue(np.array_equal(scaled(z, 1, 0), z))
        self.assertTrue((scaled(z, 4, 1) == 2.).all())
        T = np.eye(4)
        T[0, 3] = 2.
        pred = warp(z, T, np.eye(3))
        self.assertTrue((pred[:, 0] == 0.).all())
        self.assertTrue((pred[:, 6] == 1.).all())
