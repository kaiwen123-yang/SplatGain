import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from experiments.s1_history import make, evidence, render, Reader, evaluate


@unittest.skipUnless(torch is not None, "PyTorch optional")
class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.old)
        self.obs, self.y = make(100, 17)

    def test_current_is_ambiguous(self):
        for k in ("current","scene","nominal"):
            v = self.obs[k]
            self.assertTrue(torch.equal(v[::2], v[1::2]))
        self.assertTrue(torch.all(self.y[::2]+self.y[1::2]==1))
        self.assertNotIn("label", self.obs)
        self.assertNotIn("query", self.obs)
        self.assertFalse(torch.equal(self.obs["pixels"][::2], self.obs["pixels"][1::2]))

    def test_observation_order_and_independence(self):
        f, d = evidence(self.obs)
        idx = torch.tensor([9, 3, 24, 10])
        permuted = {k:v[idx] for k,v in self.obs.items()}
        for k in ("pixels","nominal"):
            permuted[k] = permuted[k].flip(1)
        h, e = evidence(permuted)
        torch.testing.assert_close(h, f[idx].flip(1))
        torch.testing.assert_close(e, d[idx].flip(1))
        for a in (False, True):
            m = Reader(a).eval()
            torch.testing.assert_close(m(h), m(f)[idx], atol=1e-6, rtol=1e-5)

    def test_exact_poses_and_no_signal(self):
        self.obs["nominal"].fill_(0.)
        im, _ = render(self.obs["scene"], self.obs["nominal"])
        self.obs["pixels"] = im[:, :, 0]
        f, d = evidence(self.obs)
        self.assertTrue(torch.isfinite(f).all())
        torch.testing.assert_close(d, torch.zeros_like(d))
        self.obs["nominal"].fill_(.43)
        im, _ = render(self.obs["scene"], self.obs["nominal"])
        self.obs["pixels"] = im[torch.arange(len(im)), :, self.y]
        r = evaluate(self.obs, self.y, {})
        self.assertEqual(r["cases"]["aligned"]["profile"]["correct"],len(self.y))
        self.assertEqual(r["cases"]["swap"]["profile"]["correct"],0)


class HistoryReadback(unittest.TestCase):
    def test_all_reported_decisions(self):
        root = json.loads((ROOT/"results/s1/history.json").read_text())
        for split in ("nominal","stress"):
            r = root[split]
            for case, rows in r["cases"].items():
                for key, row in rows.items():
                    bits = row["bits"]
                    self.assertEqual(len(bits), 512)
                    self.assertEqual(bits[::2].count("1"), row["extra"])
                    self.assertEqual(bits[1::2].count("0"), row["missed"])
                    self.assertEqual(512-row["missed"]-row["extra"], row["correct"])
                    err = sum(r["mse_if_wrong"][i//2] for i,x in enumerate(bits) if int(x)!=i%2)
                    self.assertAlmostEqual(err/len(bits),row["mse"],places=12)
                    if case=="permutation":
                        self.assertEqual(bits,r["cases"]["aligned"][key]["bits"])
