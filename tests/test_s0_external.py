from pathlib import Path
import json
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class ExternalChecks(unittest.TestCase):
    def test_shutdown_and_scores(self):
        rgb,geo,audit = [json.loads((ROOT/"results/s0"/(key+".json")).read_text())
                         for key in ("rgb","geometry","audit")]
        for name,a in audit.items():
            b,c = (x["clips"][name] for x in (rgb,geo))
            self.assertEqual(b["receipt"],c["receipt"])
            self.assertEqual(b["receipt"]["shape"],[480,640])
            for mode,run in a.items():
                self.assertEqual(run["inputs"],len(b["receipt"]["inputs"]))
                self.assertEqual(run["inputs"],run["integrated"]+run["shutdown_depth"])
                self.assertEqual(run["shutdown_depth"],b["receipt"]["trials"][mode]["checks"]["integration_gap"])
                r,g = b["methods"][mode],c["methods"][mode]
                self.assertEqual(r["points"],g["points"])
                self.assertLess(max(r["reload_mae_8bit"]),1.)
                self.assertEqual([q["uid"] for q in r["views"]],[q["uid"] for q in g["views"]])
                self.assertAlmostEqual(r["psnr_db"],-10*np.log10(np.mean([v["mse"] for v in r["views"]])))
                for cm in ("5","10"):
                    np.testing.assert_array_equal(g["counts"][cm],np.sum([v["counts"][cm] for v in g["views"]],0))
