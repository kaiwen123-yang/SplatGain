from dataclasses import replace
import json
from threading import Event
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.s8_async import ARMS, CLOCKS, ROOT, latest, schedule
from experiments.s8_async_summary import read, summary
from splatgain.async_map import AsyncMap, Consumer
from splatgain.publish import Publisher
from splatgain.real.sequence import digest


def image(field, K, pose, shape):
    return (np.ones((*shape, 6)),)


def item(i):
    return SimpleNamespace(time=float(i), K=np.eye(3), rgb=np.ones((2, 2, 3)), depth=np.ones((2, 2)))


class Deadlines(unittest.TestCase):
    def test_pairing_and_no_future_release(self):
        data = [("a", 1., 1.01), ("b", 1.1, 1.09), ("c", 1.3, 1.3)]
        self.assertEqual(schedule(data, "capture"), ([0, 10**8, 3*10**8], [10**7, 10**8, 3*10**8]))
        self.assertEqual(schedule(data, "pressure")[1], [10**7, 33333333, 66666667])
        rows = [dict(preview=1), dict(preview=2, commit=3), dict(preview=4)]
        self.assertEqual(latest(rows, 3, 0), (-1, "empty"))
        self.assertEqual(latest(rows, 3, 2), (1, "preview"))
        self.assertEqual(latest(rows, 3, 3), (1, "commit"))
        self.assertEqual(latest(rows, 2, 4), (1, "commit"))

    def test_render_slot_replacement_and_version(self):
        started, release = Event(), Event()
        def blocked(*args):
            started.set()
            if not release.wait(5.):
                raise TimeoutError()
            return image(*args)
        channel = Publisher()
        consumer = Consumer(channel, blocked)
        field = dict(ids=np.arange(1), center=np.ones((1, 3)), orientation=np.eye(3)[None],
                     log_scale=np.ones((1, 3)), opacity_logit=np.ones(1), rgb=np.ones((1, 3)))
        rows = [{}, {}, {}]
        try:
            for i, row in enumerate(rows, 1):
                version = channel.publish(i, i, field)
                consumer.submit(version, item(i), np.eye(4), row)
                if i == 1:
                    self.assertTrue(started.wait(5.))
            channel.refine(version, field)
        finally:
            release.set()
            consumer.close()
        self.assertEqual([r["output"] for r in rows], ["complete", "replaced", "complete"])
        self.assertEqual([rows[j]["refined"] for j in (0, 2)], [0, 1])
        self.assertEqual([rows[j]["superseded"] for j in (0, 2)], [1, 0])
        self.assertGreaterEqual(rows[1]["discarded"], rows[1]["enqueue"])

    def test_late_job_cannot_overwrite_next_fusion(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        from splatgain.anisotropic import Gaussians
        started, release = Event(), Event()
        field = Gaussians(torch.arange(1), torch.ones(1, 3), torch.eye(3)[None],
                          torch.zeros(1, 3), torch.zeros(1), torch.ones(1, 3))
        class Stream:
            def __init__(self):
                self.mapper = SimpleNamespace(frames=0, field=field, counts=np.ones(1))

            def push(self, _):
                self.mapper.frames += 1
                return dict(committed=True, pose=np.eye(4))

        class Engine:
            life, index = "middle2", 0

            def __init__(self):
                self.active, self.window = [], []

            def update(self, mapper, frame, T):
                self.window.append(frame)
                if len(self.window) < 3:
                    return
                started.set()
                if not release.wait(5.):
                    raise TimeoutError()
                mapper.field = replace(mapper.field, log_scale=torch.ones(1, 3))
                return dict(actions="6", retired=0, cohort="", groups=[], changed=0)

        live = AsyncMap(Stream(), Engine(), image, asynchronous=True)
        rows = [{} for _ in range(6)]
        try:
            for i in range(1, 7):
                live.push(i, item(i), rows[i-1])
                if i == 3:
                    self.assertTrue(started.wait(5.))
        finally:
            release.set()
            live.close()
        self.assertEqual(rows[2]["edit"], "expired")
        self.assertEqual(rows[5]["edit"], "busy")
        self.assertEqual(live.engine.index, 2)
        self.assertEqual(len(live.engine.window), 0)
        self.assertIsNone(live.channel.read(6, refined=True))
        self.assertEqual(live.stream.mapper.field.log_scale.sum(), 0)


class DeliveryReceipts(unittest.TestCase):
    prefix = "async_"
    clocks = CLOCKS

    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT/"results/s8"
        cls.frames = read(cls.folder/(cls.prefix+"frames.csv"))
        cls.queries = read(cls.folder/(cls.prefix+"queries.csv"))
        cls.inputs = read(cls.folder/(cls.prefix+"inputs.csv"))

    def test_summary(self):
        expected = [{k: str(v) for k, v in r.items()} for r in summary(self.frames, self.queries)]
        for row, stored in zip(expected, read(self.folder/(self.prefix+"summary.csv")), strict=True):
            for key, value in row.items():
                if key.endswith("_ms") and value:
                    self.assertAlmostEqual(float(stored[key]), float(value), places=3)
                else:
                    self.assertEqual(stored[key], value)
        self.assertEqual(len(expected), 3*len(ARMS)*len(self.clocks))
        for r in expected:
            n = int(r["inputs"])
            self.assertEqual(n, sum(int(r[k]) for k in ("complete", "replaced", "lost")))
            for ms in (100, 150, 500):
                counts = [n] + [int(r[f"{k}{ms}"]) for k in ("preview", "enqueue", "read", "render")]
                self.assertEqual(counts, sorted(counts, reverse=True))

    def test_live_versions_and_reference(self):
        archived = read(ROOT/"results/s7/sensor_live_identity.csv")
        corridor = json.loads((ROOT/"results/s6/follow11/vista_new.json").read_bytes())["arms"]
        for room in ("bonn", "vista_new"):
            hashes = {(r["packets"], r["centres"]) for r in self.inputs if r["room"] == room}
            self.assertEqual(len(hashes), 1)
            if room == "bonn":
                self.assertEqual(next(iter(hashes))[0], archived[0]["packets"])
        def key(record):
            return tuple(record[k] for k in ("room", "clock", "order", "arm"))
        cases = {key(r) for r in self.inputs}
        self.assertEqual(len(cases), len(self.inputs))
        self.assertEqual(cases, {(room, clock, order, arm) for room in ("bonn", "vista_new")
                                 for clock in self.clocks for order in ("1", "2") for arm in ARMS})
        self.assertEqual(cases, {key(r) for r in self.frames})
        self.assertEqual(cases, {key(r) for r in self.queries})
        groups = {}
        for case in cases:
            name, clock, order, arm = case
            rows = [r for r in self.frames if key(r) == case]
            queries = [q for q in self.queries if key(q) == case]
            self.assertEqual(len(rows), 24 if name == "bonn" else 18)
            self.assertEqual(len(queries)*3, len(rows)*2)
            timeline = []
            for j, r in enumerate(rows, 1):
                self.assertEqual(int(r["frame"]), j)
                points = ["rgb", "pair", "decode", "decoded", "start_push", "end_push", "preview", "enqueue"]
                points.extend(("read", "render") if r["output"] == "complete" else ("discarded",))
                times = [int(r[k]) for k in points]
                self.assertEqual(times, sorted(times))
                self.assertEqual(r["output"] == "complete", bool(r["sensor10"]))
                timeline.append({k: int(r[k]) for k in ("preview", "commit") if r[k]})
                if r["edit"] == "committed":
                    self.assertLessEqual(int(r["end_edit"]), int(r["commit"]))
                    if j < len(rows):
                        self.assertEqual(r["carried"], "1")
                        self.assertLessEqual(int(r["commit"]), int(rows[j]["start_push"]))
                else:
                    self.assertFalse(r["commit"])
                if r["cohort"]:
                    groups.setdefault((name, j), set()).add(r["cohort"])
                if r["refined"] == "1":
                    self.assertLessEqual(int(r["commit"]), int(r["read"]))
            for q in queries:
                deadline = int(q["deadline"]) if q["readout"] == "deadline" else None
                idx, kind = latest(timeline, int(q["expected"]), deadline)
                self.assertEqual((idx+1, kind), (int(q["latest"]), q["version"]))
            if arm not in ("keep", "sync_attention"):
                continue
            if name == "bonn":
                method = "keep" if arm == "keep" else "attention"
                source = next(r for r in archived if r["clock"] == "arrival"
                              and r["method"] == method and r["seed"] in ("0", "11"))
                ref = [int(source["correct"+k]) for k in ("10", "5")]
                if arm == "sync_attention":
                    actions = [r["actions"] for r in rows if r["actions"]]
                    self.assertEqual(digest(np.array(actions, dtype="S48")), source["actions"])
            else:
                name = "keep" if arm == "keep" else "fixed_middle2_11"
                ref = [corridor[name]["arrival"]["counts"][k][1] for k in ("10", "5")]
            self.assertEqual([sum(int(q["correct"+k]) for q in queries if q["readout"]=="prefix")
                              for k in ("10", "5")], ref)
        self.assertEqual(len(groups), 14)
        self.assertTrue(all(len(v) == 1 for v in groups.values()))


class ExpiredActions(unittest.TestCase):
    def test_proposals_and_actual_local_alternative(self):
        rows = read(ROOT/"results/s8/async_frames.csv")
        serial = {(r["room"], r["clock"], r["order"], r["frame"]): r for r in rows
                  if r["arm"] == "sync_attention"}
        for r in rows:
            if r["arm"] == "async_attention" and r["clock"] != "slow":
                ref = serial[r["room"], r["clock"], r["order"], r["frame"]]
                self.assertEqual(r["actions"], ref["actions"])
        local = {(r["room"], r["order"], r["frame"]): r for r in rows
                 if r["clock"] == "pressure" and r["arm"] == "async_local"}
        expired = [r for r in rows if r["edit"] == "expired" and r["clock"] == "pressure"]
        self.assertEqual(len(expired), 9)
        for row in expired:
            ref = local[row["room"], row["order"], row["frame"]]
            self.assertEqual(ref["edit"], "committed")
            self.assertEqual(ref["actions"], row["actions"])
            self.assertEqual(ref["cohort"], row["cohort"])
            self.assertEqual(row["changed"], "0")
        self.assertEqual(sum(c != "0" for r in expired for c in r["actions"]), 251)


class CUDADeliveryReceipts(DeliveryReceipts):
    prefix = "async_cuda_"
    clocks = ("capture", "pressure")

    def test_same_packets_and_centres_as_cpu(self):
        cpu = read(self.folder/"async_inputs.csv")
        self.assertEqual({tuple(r.items()) for r in self.inputs},
                         {tuple(r.items()) for r in cpu if r["clock"] in self.clocks})

    def test_published_version_and_pressure_failures(self):
        local = {(r["room"], r["order"], r["frame"]): r for r in self.frames
                 if r["clock"] == "pressure" and r["arm"] == "async_local"}
        expired = [r for r in self.frames if r["edit"] == "expired" and r["clock"] == "pressure"]
        self.assertEqual(len(expired), 14)
        for row in expired:
            ref = local[row["room"], row["order"], row["frame"]]
            self.assertEqual(ref["edit"], "committed")
            self.assertEqual(ref["actions"], row["actions"])
        self.assertEqual(sum(c != "0" for r in expired for c in r["actions"]), 386)
        for arm, refined in (("sync_attention", "1"), ("async_attention", "0")):
            edits = [r for r in self.frames if r["clock"] == "capture"
                     and r["arm"] == arm and r["edit"] == "committed"]
            self.assertEqual([r["refined"] for r in edits], [refined]*28)
