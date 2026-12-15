"""Smoke tests for the portable metrics-only dashboard. No browser required."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.real.dashboard import build_html


def _report():
    row = dict(transitions=[[0, 3, 0, 0], [1, 2, 0, 1], [0, 0, 1, 0], [1, 0, 0, 1]],
               valid_depth=10, pixels=12, available_views=2,
               old=dict(rgb_sse=2), new=dict(rgb_sse=1))
    empty = dict(transitions=[[0] * 4 for _ in range(4)], valid_depth=0, pixels=0,
                 available_views=0, old=dict(rgb_sse=0), new=dict(rgb_sse=0))
    return dict(settings=dict(tol=0.1), state_order=["near", "correct", "far", "miss"],
                regions=dict(full=row, object=empty, ring=empty, edge=row, non_edge=empty),
                views=2)


def _scene():
    return dict(name="场景 / B", reference_kind="sensor", query_ids=["a", "a", "b"],
                config={"path": "do_not_copy"},
                events=[dict(index=2, frame_id="c", scores={"paired": {"10cm": _report()}}),
                        dict(index=0, frame_id="a", scores={}),
                        dict(index=1, frame_id="b", scores={"paired": {"10cm": _report()},
                                                            "future": {"10cm": _report()}})])


def _payload(html):
    return json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])


class DashboardTests(unittest.TestCase):
    def test_embed_selection_and_missing_branch(self):
        html = build_html([_scene(), dict(name="空")])
        scene, empty = _payload(html)
        self.assertNotIn("do_not_copy", html)
        self.assertNotIn("script src=", html)
        self.assertEqual(scene["queries"], 2)
        self.assertEqual([e["index"] for e in scene["events"]], [0, 1, 2])
        self.assertNotIn("future", scene["events"][-1]["scores"])
        full = scene["events"][1]["scores"]["paired"]["10cm"]["regions"]["full"]
        self.assertEqual(full["se"], [2, 1])
        self.assertEqual(sum(full["m"]), 10)
        self.assertFalse(empty["events"])
        self.assertEqual(_payload(build_html([])), [])

    def test_escaped_identifier(self):
        s = _scene()
        s["name"] = "</script><script>alert('cannot execute')</script>"
        html = build_html([s])
        self.assertNotIn(s["name"], html)
        self.assertEqual(_payload(html)[0]["name"], s["name"])

    def test_invalid_counts_duplicate_indices_and_mixed_protocols(self):
        for error in ("counts", "index", "protocol"):
            s = _scene()
            report = s["events"][0]["scores"]["paired"]["10cm"]
            if error == "counts":
                report["regions"]["full"]["valid_depth"] += 1
            elif error == "index":
                s["events"][0]["index"] = 1
            else:
                report["settings"]["tol"] = 0.05
            with self.assertRaises(ValueError):
                build_html([s])


if __name__ == "__main__":
    unittest.main()
