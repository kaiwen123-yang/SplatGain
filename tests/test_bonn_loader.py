"""Small numerical tests for the Bonn calibration and Z-buffer conventions."""
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.real.bonn import K, ROS, SCALE, TM, align_depth, camera_pose, splat_z
from splatgain.real import bonn


class BonnDownloadTests(unittest.TestCase):
    def test_partial_zip_download_and_cache(self):
        # Synthetic data only. A large unrequested member tests selective reads.
        blob = BytesIO()
        base = "rgbd_bonn_static_close_far/"
        with ZipFile(blob, "w", ZIP_DEFLATED) as z:
            z.writestr(base + "unused", b"x" * 65536, compress_type=0)
            z.writestr(base + "groundtruth.txt", "synthetic")
            for stream in ("rgb", "depth"):
                z.writestr(base + stream + ".txt",
                           "".join(f"{i}.0 {stream}/{i}.0.png\n" for i in range(104)))
                for i in bonn.CLIP:
                    z.writestr(base + f"{stream}/{i}.0.png", bytes([i]))
        data = blob.getvalue()

        def response(request, timeout):
            start, end = map(int, request.get_header("Range")[6:].split("-"))
            r = BytesIO(data[start:end+1])
            r.status = 206
            r.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}"}
            return r

        with tempfile.TemporaryDirectory() as tmp, patch.object(bonn, "urlopen", side_effect=response) as get:
            root = Path(tmp)
            with bonn._ZipRanges(bonn.IMAGES_URL, len(data), block=2048) as src, ZipFile(src) as z:
                bonn._extract_clip(z, root, audit=False)
                self.assertEqual(len(list((root / "rgb").glob("*.png"))), 32)
                self.assertEqual(len(list((root / "depth").glob("*.png"))), 24)
                self.assertFalse((root / "depth/17.0.png").exists())
                bonn._extract_clip(z, root, audit=True)
                self.assertEqual((root / "depth/17.0.png").read_bytes(), bytes([17]))
                self.assertLess(get.call_count * 2048, len(data))
                self.assertNotIn(0, src.cache)
                (root / "rgb/8.0.png").write_bytes(b"!")
                with self.assertRaises(OSError):
                    bonn._extract_clip(z, root, audit=False)

    def test_refuse_non_range_or_short_response(self):
        for status, header, body in [(200, "", b"abcd"), (206, "bytes 0-3/8", b"a"),
                                     (206, "bytes 0-3/9", b"abcd")]:
            r = BytesIO(body)
            r.status, r.headers = status, {"Content-Range": header}
            with patch.object(bonn, "urlopen", return_value=r), self.assertRaises(OSError):
                bonn._get_range(bonn.SCAN_URL, 8, 0, 4)


class BonnCalibrationTests(unittest.TestCase):
    def test_similarity_factored_out_of_pose(self):
        # Identity quaternion and a unit translation in the mocap-file frame.
        gt = np.array([[0., 1., 2., 3., 0., 0., 0., 1.],
                       [0.04, 1., 2., 3., 0., 0., 0., -1.]])
        pose = camera_pose(gt, 0.02)
        R = pose[:3, :3]
        assert_allclose(R.T @ R, np.eye(3), atol=1e-14)
        self.assertAlmostEqual(np.linalg.det(R), 1.0)
        self.assertAlmostEqual(SCALE, 1.05929045, places=7)
        assert_allclose(SCALE * R, TM[:3, :3], atol=6e-5)
        assert_allclose(pose[:3, 3], [-1, 3, 2] + TM[:3, 3])

    def test_interpolate_marker_then_rotate_lever_arm(self):
        a = np.sqrt(0.5)
        gt = np.array([[0., 0., 0., 0., 0., 0., 0., 1.],
                       [0.04, 1., 0., 0., 0., 0., 1., 0.]])
        pose = camera_pose(gt, 0.01)
        R = ROS @ np.array([[a, -a, 0], [a, a, 0], [0, 0, 1]]) @ ROS
        assert_allclose(pose[:3, 3], [-0.25, 0., 0.] + R @ TM[:3, 3], atol=1e-12)
        assert_allclose(pose[:3, :3] * SCALE, R @ TM[:3, :3], atol=7e-5)
        with self.assertRaises(ValueError):
            camera_pose(gt, 0.06)
        gt[1, 0] = 0.2
        with self.assertRaises(ValueError):
            camera_pose(gt, 0.05)

    def test_nearest_positive_z_and_empty_pixels(self):
        buf = np.full((2, 2), np.inf)
        splat_z(buf, np.array([[5., 5., 5.], [1., 0., -1.], [0., 0., 0.]]), np.eye(3))
        splat_z(buf, np.array([[2., 2., 2.], [7., 0., 1.], [np.nan, 1., 2.]]), np.eye(3))
        assert_allclose(buf, [[np.inf, np.inf], [np.inf, 2.]])

    def test_double_timestamp_shift_and_raw_scale(self):
        # A ray at u=0 shifts right by one pixel when the depth camera center
        # moves one metric pixel right relative to the RGB frame.
        rays = np.tile(np.linalg.solve(K, [0., 0., 1.]), (1, 3, 1))
        codes = np.array([[5000, 0, 65535]], dtype=np.uint16)
        depth_pose = np.eye(4)
        depth_pose[0, 3] = SCALE / K[0, 0]
        out = align_depth(codes, rays, depth_pose, np.eye(4))
        assert_allclose(out, [[0., SCALE, 0.]], atol=1e-6)
