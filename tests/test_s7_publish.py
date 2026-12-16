from concurrent.futures import ThreadPoolExecutor
import csv
import json
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.s7_publish import ROOT, ARMS
from splatgain import publish


def field():
    return dict(ids=np.arange(2), center=np.ones((2, 3)), orientation=np.ones((2, 3, 3)),
                log_scale=np.ones((2, 3)), opacity_logit=np.ones(2), rgb=np.zeros((2, 3)))


class Publishing(unittest.TestCase):
    def test_snapshot_isolation(self):
        source = field()
        channel = publish.Publisher()
        first = channel.publish(1, 1., source)
        source["log_scale"] += 2
        np.testing.assert_array_equal(first.field["log_scale"], np.ones((2, 3)))
        with self.assertRaises(ValueError):
            first.field["log_scale"].setflags(write=True)
        with self.assertRaises(TypeError):
            first.field["rgb"] = source["rgb"]
        self.assertIsNone(channel.read(1, refined=True))
        final = channel.refine(first, source)
        self.assertIs(channel.read(1, refined=True), final)
        self.assertIs(final.field["center"], first.field["center"])
        np.testing.assert_array_equal(final.field["log_scale"], np.full((2, 3), 3.))
        self.assertIsNone(channel.refine(first, source))
        self.assertIsNone(channel.refine(final, source))

    def test_incompatible_edits_and_order(self):
        p = publish.Publisher()
        first = p.publish(1, 1., field())
        for k in ("ids", "center", "rgb"):
            obj = field()
            obj[k] += 1
            with self.assertRaises(ValueError):
                p.refine(first, obj)
        self.assertIsNone(p.refine(publish.Publisher().publish(1, 1., field()), field()))
        for frame, t in ((0, 2.), (1, 2.), (2, 1.), (2, np.nan)):
            with self.assertRaises(ValueError):
                p.publish(frame, t, field())
        self.assertIs(first, p.read(1))

    def test_wait_and_supersession(self):
        p = publish.Publisher()
        self.assertIsNone(p.read(1, timeout=.001))
        with ThreadPoolExecutor(max_workers=1) as jobs:
            work = jobs.submit(p.read, 1, refined=True, timeout=2.)
            first = p.publish(1, .1, field())
            final = p.refine(first, field())
            self.assertIs(work.result(timeout=3.), final)
            work = jobs.submit(p.read, 2, refined=True, timeout=2.)
            p.publish(2, .2, field())
            p.publish(3, .3, field())
            self.assertIsNone(work.result(timeout=3.))
        self.assertIsNone(p.read(1))

    def test_expiry_during_copy(self):
        p = publish.Publisher()
        first = p.publish(1, .1, field())
        started, resume = Event(), Event()
        freeze = publish._freeze
        def pause(obj, previous=None):
            if previous is not None:
                started.set()
                self.assertTrue(resume.wait(3.))
            return freeze(obj, previous)
        with patch.object(publish, "_freeze", pause), ThreadPoolExecutor(max_workers=1) as jobs:
            work = jobs.submit(p.refine, first, field())
            self.assertTrue(started.wait(3.))
            second = p.publish(2, .2, field())
            resume.set()
            self.assertIsNone(work.result(timeout=3.))
            self.assertIs(p.read(2), second)

    def test_expiry_before_publication(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        from splatgain.duration import remember
        state = field()
        hits = np.ones(2, dtype=int)
        old = remember(0, state, np.arange(2), hits, np.array([6, 6]), np.array([.02, .04]))
        state["log_scale"] *= 2
        mapper = SimpleNamespace(field=SimpleNamespace(**{k: torch.from_numpy(v) for k, v in state.items()}),
                                 counts=hits, frames=9)
        policy = SimpleNamespace(active=[old], window=[1, 2], index=2, life="middle2")
        preview, count = publish.expiring_preview(mapper, policy)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(preview["log_scale"], [[2, 2, 2], [1, 1, 1]])
        np.testing.assert_array_equal(mapper.field.log_scale.numpy(), np.full((2, 3), 2.))
        self.assertIs(policy.active[0], old)
        mapper.frames = 10
        with self.assertRaises(ValueError):
            publish.expiring_preview(mapper, policy)

    def test_live_receipts(self):
        with (ROOT / "results/s7/publish.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        with (ROOT / "results/s7/publish_repeat.csv").open(encoding="utf8", newline="") as f:
            for one, two in zip(rows, csv.DictReader(f), strict=True):
                for k, value in one.items():
                    if not k.endswith("_ms"):
                        self.assertEqual(two[k], value)
        expected = {}
        for room in ("vista_new", "bonn", "vista_b3"):
            doc = json.loads((ROOT / f"results/s6/follow11/{room}.json").read_bytes())
            for key in ARMS:
                arm = doc["arms"][key + "_11"]
                for j, event in enumerate(arm["events"]):
                    expected[room, key, 3*j+3] = (arm["arrival"]["per_view"][j], event["retired"])
        for r in rows:
            v, retired = expected.pop((r["room"], r["arm"], int(r["frame"])))
            self.assertEqual([r["query"], int(r["final10"]), int(r["final5"])], v[:3])
            self.assertEqual(int(r["retired"]), retired)
            if not retired:
                self.assertEqual([r["preview10"], r["preview5"]], [r["raw10"], r["raw5"]])
            self.assertGreater(float(r["gap_ms"]), float(r["decision_ms"]))
        self.assertFalse(expected)

    def test_pre_expiry_exposure_in_delivery_model(self):
        from experiments.s7_delivery import provisional, receipts, uniform
        with (ROOT / "results/s7/publish.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        for arm, count, delta in (("fixed_middle2", 14, 134), ("fixed_mlp_middle2", 13, 152)):
            exposed = []
            for name in ("bonn", "vista_new", "vista_b3"):
                records = [r for r in rows if r["room"] == name and r["arm"] == arm]
                for trial in receipts(name)["follow11"]["timing"][arm+"_11"]:
                    idx, slack = uniform(trial["elapsed"], 100)
                    flags = provisional(trial, idx, slack, 5)
                    exposed.extend(r for r, use in zip(records, flags, strict=True) if use)
            self.assertEqual(len(exposed), count)
            self.assertTrue(all(int(r["retired"]) > 0 for r in exposed))
            self.assertEqual(sum(int(r["preview10"]) - int(r["raw10"]) for r in exposed), delta)
