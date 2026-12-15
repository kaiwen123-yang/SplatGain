"""No measurements of elapsed time. Real map inputs can be checked by opt-in."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.b2.png import StreamSequence, read_png
from splatgain.real.sequence import Sequence

try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None


@unittest.skipUnless(sys.platform.startswith("linux") and Image is not None, "Linux + libpng and Pillow")
class StreamTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.rng = np.random.default_rng(343)

    def test_integer_samples_and_color_conversion(self):
        path = self.dir / "frame.png"
        for mode in ("RGB", "RGBA", "L", "LA", "P", "1", "I;16"):
            src = Image.fromarray(self.rng.integers(0, 256, (13, 19, 3), dtype=np.uint8))
            if mode == "I;16":
                raw = self.rng.integers(0, 65536, (13, 19), dtype=np.uint16)
                raw[0, :5] = [0, 1, 255, 256, 65535]
                im = Image.fromarray(raw)
            else:
                im = src.convert(mode)
            im.save(path)
            for rgb in ([True, False] if mode in ("L", "I;16") else [True]):
                with Image.open(path) as im:
                    ref = np.asarray(im.convert("RGB") if rgb else im)
                for stride in (1, 2, 3, 4, 8):
                    with self.subTest(mode=mode, stride=stride, rgb=rgb):
                        sampled, shape = read_png(path, stride, rgb=rgb)
                        start = (stride - 1) // 2
                        self.assertEqual(shape, (13, 19))
                        np.testing.assert_array_equal(sampled, ref[start::stride, start::stride])
                        self.assertEqual(sampled.dtype, np.uint16 if not rgb and mode == "I;16"
                                         else np.uint8)

    def test_registration_stride_and_format_errors(self):
        path = self.dir / "frame.png"
        path.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            read_png(path, 4, rgb=True)
        Image.new("RGB", (2, 2)).save(path)
        for stride, rgb in [(0, True), (1, False), (10, True)]:
            with self.assertRaises(ValueError):
                read_png(path, stride, rgb=rgb)
        # Matching decimated shapes cannot hide mismatched original shapes.
        path = self._fixture("depth.png", (16, 18))
        seq = StreamSequence(path, 4)
        with self.assertRaises(ValueError):
            seq._read(seq.maps[0], False)
        with self.assertRaises(ValueError):
            seq._read(seq.queries[0], False)

    def _fixture(self, name, size):
        rgb = self.rng.integers(0, 256, (15, 18, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(self.dir / "rgb.png")
        depth = self.rng.integers(1, 6000, size, dtype=np.uint16)
        if name.endswith(".npy"):
            depth = depth.astype(np.float32)
            depth[1, 1], depth[5, 1] = np.nan, -1
            np.save(self.dir / name, depth)
        else:
            Image.fromarray(depth).save(self.dir / name)
        rec = dict(id="a", role="map", timestamp=0, rgb="rgb.png", depth=name,
                   depth_scale=1000, T_wc=np.eye(4).tolist(), K=[[80, 1, 9], [0, 79, 7], [0, 0, 1]])
        query = dict(id="b", role="query", timestamp=1, rgb="unused.png", reference="unused.npy")
        path = self.dir / "seq.json"
        path.write_text(json.dumps(dict(name="fixture", reference_kind="fixture", frames=[rec, query])))
        return path

    def test_b1_frame_match_png_and_mmap(self):
        for name in ("depth.npy", "depth.png"):
            path = self._fixture(name, (15, 18))
            for stride in (1, 4, 7):
                original = Sequence(path, stride).mapping()[0]
                streamed = StreamSequence(path, stride).mapping()[0]
                self.assertEqual(original.fingerprint, streamed.fingerprint)

    @unittest.skipUnless(os.environ.get("SPLATGAIN_CHECK_STREAM_ARCHIVES") == "1",
                         "Optional local tx02 input hash check")
    def test_all_archived_frame_fingerprints(self):
        for scene, count in (("bonn", 24), ("vista", 36)):
            root = Path("work/real") / scene
            archive = json.loads((root / "tx02/manifest.json").read_text(encoding="utf-8"))
            seq = StreamSequence(root / "sequence.json", archive["config"]["stride"])
            self.assertEqual(archive["sequence_sha256"], seq.sha)
            self.assertEqual(len(seq.maps), count)
            for rec, event in zip(seq.maps, archive["events"], strict=True):
                frame = seq._read(rec, False)
                self.assertEqual(frame.uid, event["frame_id"])
                self.assertEqual(frame.fingerprint, event["input_hash"])


if __name__ == "__main__":
    unittest.main()
