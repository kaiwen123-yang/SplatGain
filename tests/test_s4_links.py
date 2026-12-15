import json
from hashlib import sha256
from pathlib import Path
import unittest
try:
    import torch
except ImportError:
    torch = None


class Link(unittest.TestCase):
    @unittest.skipUnless(torch is not None,"requires PyTorch")
    def test_totals_and_extremes(self):
        from splatgain.rayrisk import intensity,feasible
        a = torch.linspace(-20.,30.,72,dtype=torch.float64).reshape(2,6,6).requires_grad_(True)
        y = intensity(a,"split",feasible())
        torch.testing.assert_close(y.unflatten(-1,(2,3)).sum(-1),torch.nn.functional.softplus(a[...,:2]))
        self.assertEqual(y[...,~feasible()].sum(),0)
        for kind in ("log","scaled","softplus","split"):
            result = intensity(a,kind,feasible())
            self.assertTrue(torch.isfinite(result).all())
            result.sum().backward()
            self.assertTrue(torch.isfinite(a.grad).all())

    def test_link_suite_integrity(self):
        folder = Path(__file__).resolve().parents[1]/"results/s4"
        raw = (folder/"links.json").read_bytes()
        scores = json.loads((folder/"links_scores.json").read_bytes())
        cal = json.loads((folder/"links_calibration.json").read_bytes())
        self.assertEqual(scores["source"],sha256(raw).hexdigest())
        self.assertEqual(cal["decisions"],scores["source"])
        self.assertEqual(len(json.loads(raw)["fits"]),72)
        for n,d in scores["clips"].items():
            self.assertEqual(len(d["arrival"]),28)
            self.assertEqual(len(cal["clips"][n]),18)
            for clock in ("arrival","final"):
                for v in d[clock].values():
                    z = v["total"]
                    self.assertEqual(z[1]-d[clock]["keep"]["total"][1],z[5]-z[6])
