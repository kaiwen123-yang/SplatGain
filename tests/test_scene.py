import json
import unittest
import numpy as np
from experiments.paired_scene import ROOT, run, splat_maps, reference, outcomes
from splatgain.decision import gains, transitions


class SceneTests(unittest.TestCase):
    def test_pairing(self):
        poses = np.array([[0, 0], [1, -1], [-1, 1]])
        maps = splat_maps()
        self.assertEqual(len(maps), 22)
        for key, rows in outcomes(maps, poses).items():
            self.assertTrue((maps[key] <= maps[()]).all())
            for value, truth in zip(rows, reference(poses)):
                np.testing.assert_allclose(value, gains(transitions(maps[()], maps[key], truth)),
                                           atol=1e-14)

    def test_snapshot(self):
        result = run()
        expected = json.loads((ROOT / "results/paired_scene.json").read_text(encoding="utf8"))
        for key, row in result["methods"].items():
            self.assertEqual(row["counts"], expected["methods"][key]["counts"])
            self.assertLessEqual(row["mean_actions"], 2)
            self.assertAlmostEqual(row["net"], row["coverage"] - result["methods"]["skip"]["coverage"])
            self.assertLessEqual(row["net"], result["methods"]["hindsight"]["net"] + 1e-12)
