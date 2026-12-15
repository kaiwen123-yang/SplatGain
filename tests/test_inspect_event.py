import base64
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
try:
    from PIL import Image
except ModuleNotFoundError as exc:
    if exc.name != "PIL":
        raise
    raise unittest.SkipTest("Optional Pillow dependency unavailable") from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.real import inspect_event as viewer


def sample(uid):
    q = SimpleNamespace(uid=uid, mask=None, depth=np.array([[1, 1, 1, 0]], np.float32),
                        rgb=np.full((1, 4, 3), 0.3, np.float32))
    a = np.zeros((1, 4, 5), np.float32)
    b = a.copy()
    a[..., 4] = [np.inf, 1, 1.08, np.inf]
    b[..., 4] = [1, 0.7, 1, 1]
    return q, a, b


def decode(uri):
    return np.asarray(Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1]))))


class InspectorTests(unittest.TestCase):
    def test_pixels_and_packed_depth(self):
        q, a, b = sample("id")
        v, report = viewer._pack(q, a, b, 0.1)
        self.assertEqual(report["regions"]["full"]["valid_depth"], 3)
        self.assertEqual((v["stats"]["gain_count"], v["stats"]["harm_count"]), (1, 1))
        colors = decode(v["overlay"])[0]
        np.testing.assert_array_equal(colors[[0, 1, 3]], [viewer._GAIN, viewer._HARM, viewer._UNKNOWN])
        np.testing.assert_array_equal(decode(v["depth"][1])[0, 0], viewer._MISS)
        raw = np.frombuffer(base64.b64decode(v["values"]), "<f4").reshape(1, 4, 3)
        np.testing.assert_equal(raw[..., 0], q.depth)
        np.testing.assert_equal(raw[..., 1], a[..., 4])
        self.assertEqual(viewer._pack(q, a, b, 0.05)[0]["stats"]["gain_count"], 2)

    @patch.object(viewer, "Replay")
    def test_selection_and_unavailable_branch(self, ctor):
        q, a, b = sample("alpha")
        r = ctor.return_value
        r.records = [{}]
        r.frames = [q]
        r.queries = [q, sample("beta")[0]]
        r.seq.name = "test</script>"
        r.meta = {"reference_kind": "sample"}
        r.cfg.q = 0.5
        r.branch.return_value = ({"skip": 1, "after": 2}, {"paired": ("skip", "after")}, ())
        r.render_view.return_value = {"skip": a, "after": b}
        for key, count in [(None, 2), ("beta", 1)]:
            page = viewer.inspect_event("s", "a", 0, query_id=key)
            self.assertNotIn(r.seq.name, page)
            payload = json.loads(page.split('id="data">')[1].split("</script>")[0])
            self.assertEqual(len(payload["frames"]), count)
            self.assertEqual(payload["aggregate"]["gain_count"], count)
        for option in ({"query_id": "absent"}, {"branch": "future"}, {"cm": 15}):
            with self.assertRaises(ValueError):
                viewer.inspect_event("s", "a", 0, **option)
        with self.assertRaises(ValueError):
            viewer.inspect_event("s", "a", -1)


if __name__ == "__main__":
    unittest.main()
