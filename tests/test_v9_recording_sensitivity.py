"""Every test is offline. No timing, training or test-camera access."""
from math import log10
from unittest import TestCase

from experiments.v9_recording_sensitivity import comparisons, estimates


class RecordingSensitivity(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(comparisons())

    def test_pool_before_converting_to_decibels(self):
        first = dict(views=1, valid=2, ok10=2, ok2=1, miss=0, close=0, distant=0,
                     edge=1, edge10=1, sse=10, channels=10, ssim=.2, lpips=.8,
                     r3_n=1, r7_n=1, r3_hit=1, r7_hit=0)
        second = dict(first, views=3, valid=8, ok10=3, close=5, sse=270, channels=30,
                      ssim=.6, lpips=.4, r3_n=9, r3_hit=1)
        out = estimates([first, second], True)
        self.assertEqual(out["ok10_pct"], 50.)
        self.assertEqual(out["r3"], 20.)
        self.assertAlmostEqual(out["psnr"], 10 * log10(255**2/7))
        self.assertAlmostEqual(out["ssim"], .5)
        self.assertAlmostEqual(out["lpips"], .5)

    def test_no_round_or_control_substitution(self):
        by_key = {(r["phase"], r["arm"], r["reference"], r["group"], r["omit"], r["measure"]): r
                  for r in self.rows}
        self.assertEqual(len(by_key), 450)
        for row in self.rows:
            self.assertEqual(row["maps"], row["rounds"] * (4 if row["omit"] == "none" else 3))
            self.assertEqual(row["passed"], 8 - len(list(filter(None, row["failed"].split("|")))))
            self.assertNotIn("speed", row)
        self.assertEqual(by_key["v9", "profile", "original", "complete", "none", "equal"]["rounds"], 5)
        self.assertEqual(by_key["v9", "profile", "original", "paired", "none", "equal"]["rounds"], 6)

    def test_desk_and_room_dependence(self):
        profile = {(r["reference"], r["omit"], r["measure"]): r for r in self.rows
                   if r["group"] == "complete" and r["arm"] == "profile"}
        self.assertEqual(profile["go", "none", "equal"]["passed"], 8)
        self.assertEqual(profile["go", "1_desk", "equal"]["failed"], "ssim")
        self.assertEqual(profile["go", "1_desk", "pooled"]["failed"], "ssim|lpips")
        self.assertLess(profile["go", "1_room", "pooled"]["r7"], 0.)
        self.assertLess(profile["original", "1_room", "equal"]["ok2_pct"], .02)
        self.assertGreater(min(r["close_pct"] for k, r in profile.items() if k[0] == "original"), 0.)
