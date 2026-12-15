from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from PIL import Image
except ImportError:
    Image = None


@unittest.skipUnless(sys.platform.startswith("linux") and Image is not None, "Linux + Pillow")
class RealReplayTests(unittest.TestCase):
    def setUp(self):
        from splatgain.real.mapping import Config, capture
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.seq = root / "sequence.json"
        self.out = root / "archive"
        frames = []
        for i in range(6):
            rgb, depth = f"{i}.png", f"{i}.npy"
            Image.fromarray(np.full((18, 24, 3), 100+i, np.uint8)).save(root / rgb)
            np.save(root / depth, np.full((18, 24), 1700., np.float32))
            T = np.eye(4)
            T[0, 3] = .002*i
            rec = dict(K=[[40, 0, 12], [0, 40, 9], [0, 0, 1]],
                       T_wc=T.tolist(), timestamp=i, id=str(i), rgb=rgb)
            if i in (2, 5):
                rec.update(role="query", reference=depth, reference_scale=1000)
            else:
                rec.update(role="map", depth=depth, depth_scale=1000)
            frames.append(rec)
        self.info = dict(name="synthetic_fixture", reference_kind="plane", frames=frames)
        self.seq.write_text(json.dumps(self.info))
        self.cfg = Config(stride=1, tile=6, quota=3)
        self.manifest = capture(self.seq, self.out, self.cfg)

    def test_exact_replay_and_placebo(self):
        from splatgain.real.replay import Replay
        r = Replay(self.seq, self.out)
        self.assertEqual(len(r.frames), 4)
        self.assertEqual(len(r.queries), 2)
        event = r.event(1, ())
        self.assertEqual(event["n_extra"], 3)
        self.assertEqual(event["after"], event["skip_hash"])
        self.assertEqual(event["lookahead"], 2)
        self.assertEqual(event["stage_hashes"]["step_2"], event["after"])
        geom = lambda k: event["scores"][k]["10cm"]["regions"]["full"]["net_count"]
        self.assertEqual(geom("step_1") + geom("step_2"), geom("refine"))
        for key in ["paired", "future", "insert"]:
            roi = event["scores"][key]["10cm"]["regions"]["full"]
            self.assertEqual(roi["gain_count"] + roi["harm_count"], 0)
            self.assertTrue(roi["new"]["rgb_sse"] == roi["old"]["rgb_sse"])
        self.assertNotIn("future", r.event(2)["scores"])
        self.assertEqual(r.event(0)["n_extra"], 0)
        with self.assertRaises(ValueError):
            r.branch(1, (3,))

    def test_single_drop_and_control(self):
        from splatgain.real.replay import Replay
        r = Replay(self.seq, self.out)
        states, _, _ = r.branch(1, (1,))
        self.assertEqual(len(states["after"].points) - len(states["skip"].points), 1)
        self.assertEqual(len(states["after_h"].points) - len(states["skip_h"].points), 1)
        self.assertEqual(states["after_h"].fingerprint, r.final.fingerprint)

    def test_query_changes_do_not_enter_map(self):
        from splatgain.real.mapping import capture
        for i in [2, 5]:
            (self.root / f"{i}.png").unlink()
            (self.root / f"{i}.npy").unlink()
        repeat = capture(self.seq, self.root / "second", self.cfg)
        for a, b in zip(self.manifest["events"], repeat["events"]):
            for k in ("before", "after", "action", "input_hash"):
                self.assertEqual(a[k], b[k])

    def test_cross_split_reuse_forbidden(self):
        from splatgain.real.sequence import Sequence
        self.info["frames"][2]["rgb"] = "0.png"
        self.seq.write_text(json.dumps(self.info))
        with self.assertRaisesRegex(ValueError, "Cross-split"):
            Sequence(self.seq)

    def test_reject_changed_input(self):
        from splatgain.real.replay import Replay
        np.save(self.root / "0.npy", np.full((18, 24), 900.))
        with self.assertRaisesRegex(ValueError, "input or state"):
            Replay(self.seq, self.out)

    def test_reject_changed_optimizer(self):
        from splatgain.real.replay import Replay
        r = Replay(self.seq, self.out)
        path = self.out / "00001.npz"
        with np.load(path) as archive:
            rows = dict(archive)
        rows["velocity"][0, 1] += .02
        np.savez(path, **rows)
        with self.assertRaisesRegex(ValueError, "Corrupt event"):
            r.branch(1)
