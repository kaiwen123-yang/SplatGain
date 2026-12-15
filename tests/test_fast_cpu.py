"""Fast CPU must preserve the ordered reference renderer bit for bit."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.real.render import Renderer


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux/WSL reference backend")
class FastCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpu = Renderer("cpu")
        cls.fast = Renderer("fast_cpu")

    def paired(self, points, K, pose, size, threshold=0.5):
        rng = np.random.default_rng(143)
        target = rng.random((*size, 3), dtype=np.float32)
        cpu, fast = self.cpu, self.fast
        if threshold != 0.5:
            cpu, fast = Renderer("cpu", threshold), Renderer("fast_cpu", threshold)
        self.assertEqual(cpu.lib._name, fast.lib._name)
        reference = None
        for rgb in [None, target]:
            a, g = cpu(points, K, pose, size, rgb)
            b, h = fast(points, K, pose, size, rgb)
            self.assertTrue(a.tobytes() == b.tobytes(), "color, opacity or first-hit mismatch")
            if rgb is None:
                self.assertIsNone(h)
                reference = b
            else:
                self.assertTrue(b.tobytes() == reference.tobytes())
                self.assertTrue(g.tobytes() == h.tobytes(), "gradient mismatch")
        return reference

    def test_empty_and_out_of_frustum(self):
        self.paired(np.empty((0, 8)), np.eye(3), np.eye(4), (1, 1))
        pts = [[0, 0, -1, .01, 1, .4, .3, .4], [500, 0, 1, .01, 0, 0, 1, .4]]
        img = self.paired(pts, np.eye(3), np.eye(4), (9, 13))
        self.assertTrue(np.all(np.isposinf(img[..., 4])))

    def test_tied_depth_and_exact_threshold(self):
        # The second splat is visible after threshold crossing and still contributes RGB.
        pts = [[0, 0, 1, .01, 1, 0, 0, .5], [0, 0, 1, .01, 0, 0, 1, .5]]
        im = self.paired(pts, np.eye(3), np.eye(4), (3, 17))
        np.testing.assert_array_equal(im[0, 0], [.5, 0, .25, .75, 1])
        rev = self.paired(pts[::-1], np.eye(3), np.eye(4), (1, 1), .8)
        self.assertTrue(np.isposinf(rev[0, 0, 4]))
        self.assertEqual(rev[0, 0, 2], .5)

    def test_cache_boundary_and_overflow(self):
        # The center lane may overflow, while other lanes in the bin stay empty.
        rng = np.random.default_rng(182)
        K = np.array([[60., 0., 4.], [0., 50., 1.], [0., 0., 1.]])
        pts = rng.random((331, 8), dtype=np.float32)
        pts[:, :2] = 0
        pts[:, 2] += 1
        pts[:, 3] = .001
        pts[:, 7] = .004
        for count in (127, 128, 129, 331):
            with self.subTest(count=count):
                self.paired(pts[:count], K, np.eye(4), (3, 9))
        pts[:, 7] = .985
        self.paired(pts, K, np.eye(4), (3, 9))

    def test_random_non_square_skew_and_partial_tiles(self):
        rng = np.random.default_rng(824)
        K = np.array([[61., 3.25, 21.3], [0., 48., 15.4], [0., 0., 1.]])
        pose = np.eye(4)
        pose[:3, 3] = [.03, .04, -.08]
        for width in (39, 40, 41):
            pts = rng.random((1300, 8), dtype=np.float32)
            pts[:, :2] -= .5
            pts[:, 2] += .5
            pts[:, 3] = .001 + .06 * pts[:, 3]
            pts[:, 7] = .01 + .98 * pts[:, 7]
            for q in (.1, .5, .95):
                with self.subTest(width=width, q=q):
                    self.paired(pts, K, pose, (31, width), q)

    def test_transaction_chain(self):
        try:
            from splatgain.real.mapping import Config, State, action_digest, apply_action, propose
        except ModuleNotFoundError as exc:
            if exc.name == "PIL":
                self.skipTest("Frame loader needs Pillow")
            raise
        rng = np.random.default_rng(72)
        cfg, a, b = Config(quota=5), State.empty(), State.empty()
        for i in range(4):
            frame = SimpleNamespace(size=(16, 21), K=np.array([[40, 0, 9], [0, 40, 7], [0, 0, 1.]]),
                                    pose=np.eye(4), rgb=rng.random((16, 21, 3), dtype=np.float32),
                                    depth=rng.uniform(1, 1.1, (16, 21)).astype(np.float32))
            frame.pose[0, 3] = .01 * i
            x, y = propose(a, frame, cfg, self.cpu), propose(b, frame, cfg, self.fast)
            self.assertEqual(action_digest(x), action_digest(y))
            a, b = apply_action(a, x, frame, cfg, self.cpu), apply_action(b, y, frame, cfg, self.fast)
            self.assertEqual(a.fingerprint, b.fingerprint)


if __name__ == "__main__":
    unittest.main()
