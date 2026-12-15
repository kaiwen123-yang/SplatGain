"""Small synthetic fixtures. No dataset checkout or network required."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
try:
    from PIL import Image
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("VisTa3D decoding requires Pillow") from exc

from splatgain.real import vista


class VistaInputTests(unittest.TestCase):
    def test_xyzw_and_extrinsics(self):
        r = np.sqrt(0.5)
        t = vista.camera_to_world([12, 1, 2, 3, 0, 0, r, r])
        np.testing.assert_allclose(t @ [1, 0, 0, 1], [1, 3, 3, 1], atol=1e-12)
        np.testing.assert_allclose(t, vista.camera_to_world([12, 1, 2, 3, 0, 0, -r, -r]))
        with self.assertRaises(ValueError):
            vista.camera_to_world([12, 1, 2, 3, 0, 0, 0, 0])

    def test_clock_not_csv_offset(self):
        stamps = [f"2026-04-21T20:43:13.{ms}" for ms in (300, 533, 658)]
        poses = np.array([[74593.533, 0, 0, 0, 0, 0, 0, 1]])
        index, stamp, _ = next(vista.match_frames(stamps, poses))
        self.assertEqual((index, stamp), (1, stamps[1]))
        for invalid in (stamps[:1], stamps + [stamps[-1]], stamps[::-1]):
            with self.assertRaises(ValueError):
                list(vista.match_frames(invalid, poses))

    def test_expected_reprojection_direction(self):
        k = np.diag([100., 100., 1.])
        pose = np.eye(4)
        pose[0, 3] = 0.02
        u, v, z, valid = vista._project(np.ones((5, 5)), k, np.linalg.inv(pose))
        # Camera moves two centimetres right, a static 1 m point shifts two pixels left.
        self.assertEqual((u[-1], v[-1], z[-1]), (2, 4, 1))
        self.assertEqual(valid.tolist(), [False, True, False, True])

    def test_manifest_and_cache_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stamps = [f"2026-04-21T00:00:01.{d}00" for d in range(4)]
            (root / "frames.csv").write_text("wallclock_iso\n" + "\n".join(stamps), encoding="utf-8")
            poses = np.zeros((4, 8))
            poses[:, 0] = [1., 1.1, 1.2, 1.3]
            poses[:, -1] = 1
            np.savetxt(root / "CameraTrajectory.txt", poses)
            (root / "data").mkdir()
            np.save(root / "data/intrinsics.npy", np.diag([400., 400., 1.]))
            arrays = {"rgb": np.full((480, 640, 3), 43, dtype=np.uint8),
                      "mask": np.full((480, 640), 255, dtype=np.uint8),
                      "depth": np.full((480, 640), 1000, dtype=np.uint16),
                      "reference": np.full((480, 640), 256, dtype=np.uint16)}
            digests = []
            for name in vista.META:
                digests.append(sha256((root / name).read_bytes()).hexdigest())
            for key, channel in vista.FIELDS.items():
                records = []
                for stamp in stamps:
                    rel = f"data/{channel}/{stamp}.png"
                    path = root / rel.replace(":", "_")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(arrays[key]).save(path)
                    records.append({"path": vista.SCENE + "/" + rel,
                                    "lfs": {"oid": sha256(path.read_bytes()).hexdigest()}})
                (root / f"tree_{channel}.json").write_text(json.dumps(records), encoding="utf-8")
            with patch.object(vista, "META_HASHES", digests), patch.object(vista, "urlopen") as net:
                seq = vista.build_sequence(root, count=4)
                self.assertEqual([row["role"] for row in seq["frames"]], ["map"] * 3 + ["query"])
                for row in seq["frames"][:3]:
                    self.assertFalse({"reference", "reference_scale", "mask"}.intersection(row))
                    self.assertEqual(row["depth_scale"], 1000.)
                    self.assertNotIn(":", row["depth"])
                query = seq["frames"][-1]
                self.assertNotIn("depth", query)
                self.assertEqual(query["reference_scale"], 256.)
                self.assertEqual(len(seq["sha256"]), 12)
                self.assertEqual(vista.check_scales(root, seq)["raw_to_reference_ratio"], 1.)
                qc = vista.check_projection(root, seq)
                self.assertEqual(qc["pair_medians"]["c2w_median_m"], 0.)
                self.assertEqual(qc["pair_medians"]["c2w_rgb_mae"], 0.)
                vista.write_sequence(root, seq)
                self.assertEqual(json.loads((root / "sequence.json").read_bytes()), seq)
                (root / query["rgb"]).write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "cached content"):
                    vista.build_sequence(root, count=4)
                net.assert_not_called()


if __name__ == "__main__":
    unittest.main()
