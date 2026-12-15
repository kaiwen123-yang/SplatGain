"""Replay committed map states and controlled alternatives without query leakage."""
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import time

import numpy as np

from .mapping import (Config, State, action_digest, apply_action, load_event, optimize,
                      propose, save_json)
from .metrics import aggregate_views, evaluate_view
from .render import Renderer
from .sequence import Sequence


class Replay:
    def __init__(self, sequence, archive, device="cpu"):
        self.root = Path(archive)
        self.meta = json.loads((self.root / "manifest.json").read_text(encoding="utf8"))
        if self.meta["format"] != "splatgain-events-1":
            raise ValueError("Unknown event format")
        self.cfg = Config(**self.meta["config"])
        self.cfg.validate()
        self.seq = Sequence(sequence, self.cfg.stride)
        if self.seq.sha != self.meta["sequence_sha256"]:
            raise ValueError("Sequence manifest changed after capture")
        self.records = self.meta["events"]
        self.frames = self.seq.mapping()
        if not self.records or len(self.records) != len(self.frames):
            raise ValueError("Incomplete event record")
        prev = State.empty().fingerprint
        for i, (rec, frame) in enumerate(zip(self.records, self.frames)):
            if (rec["index"] != i or rec["frame_id"] != frame.uid
                    or rec["input_hash"] != frame.fingerprint or rec["before"] != prev):
                raise ValueError(f"Bad input or state chain at event {i}")
            prev = rec["after"]
        with np.load(self.root / "final.npz", allow_pickle=False) as f:
            self.final = State(f["points"], f["velocity"])
        if self.final.fingerprint != prev:
            raise ValueError("Final state mismatch")
        self.mapper = Renderer("cpu", self.cfg.q)
        self.renderer = self.mapper if device == "cpu" else Renderer(device, self.cfg.q)
        self.device = device
        # Queries are only loaded after the immutable transaction log is present.
        self.queries = self.seq.scoring()
        if [q.uid for q in self.queries] != self.meta["query_ids"]:
            raise ValueError("Query assignment mismatch")

    def read(self, i):
        old, action = load_event(self.root, i)
        rec = self.records[i]
        if old.fingerprint != rec["before"] or action_digest(action) != rec["action"]:
            raise ValueError(f"Corrupt event {i}")
        return old, action

    def branch(self, i, omit=None):
        """omit=None skips all optional additions. A tuple skips the specified indices."""
        old, action = self.read(i)
        rec = self.records[i]
        cfg, frame = self.cfg, self.frames[i]
        expected = propose(old, frame, cfg, self.mapper)
        if action_digest(expected) != rec["action"]:
            raise ValueError(f"Candidate list drift at {i}")
        n = len(action["extra"])
        drop = tuple(range(n)) if omit is None else tuple(sorted(omit))
        if len(set(drop)) != len(drop) or any(j < 0 or j >= n for j in drop):
            raise ValueError("Bad local candidate ID")
        base = old.add(action["base"])
        write = base.add(action["extra"])
        control = base.add(np.delete(action["extra"], list(drop), axis=0))
        committed = write
        trajectory = []
        for _ in range(cfg.steps):
            committed = optimize(committed, frame, cfg, self.mapper, steps=1)
            trajectory.append(committed)
        if committed.fingerprint != rec["after"]:
            raise ValueError(f"Actual update not reproducible at {i}")
        skip = optimize(control, frame, cfg, self.mapper)
        check = apply_action(old, action, frame, cfg, self.mapper, drop)
        if skip.fingerprint != check.fingerprint:
            raise ValueError(f"Null replay not deterministic at {i}")
        states = {"before": old, "base": base, "control": control, "insert": write,
                  "after": committed, "skip": skip}
        pairs = {"update": ("before", "after"), "base": ("before", "base"),
                 "insert": ("control", "insert"), "refine": ("insert", "after"),
                 "paired": ("skip", "after")}
        for k, step in enumerate(trajectory, 1):
            name = f"step_{k}"
            states[name] = step
            pairs[name] = ("insert" if k == 1 else f"step_{k-1}", name)
        h = cfg.horizon
        if i + h < len(self.frames):
            # Never regenerate future proposals from the alternate branch.
            other, actual = skip, committed
            for j in range(i + 1, i + h + 1):
                _, future = self.read(j)
                other = apply_action(other, future, self.frames[j], cfg, self.mapper)
                actual = apply_action(actual, future, self.frames[j], cfg, self.mapper)
                if actual.fingerprint != self.records[j]["after"]:
                    raise ValueError(f"Future plan drift at {j}")
            states.update(skip_h=other, after_h=actual)
            pairs["future"] = ("skip_h", "after_h")
        return states, pairs, drop

    def render_view(self, states, query):
        images, cache = {}, {}
        for name, state in states.items():
            key = state.fingerprint
            if key not in cache:
                cache[key] = self.renderer(state.points, query.K, query.pose, query.size)[0]
            images[name] = cache[key]
        return images

    def event(self, i, omit=None, details=None):
        start = time.perf_counter()
        states, pairs, drop = self.branch(i, omit)
        replayed = time.perf_counter()
        per_view = {}
        for query in self.queries:
            images = self.render_view(states, query)
            view = {}
            for name, (left, right) in pairs.items():
                a, b = images[left], images[right]
                view[name] = {f"{cm}cm": evaluate_view(
                    a[:, :, 4], b[:, :, 4], query.depth,
                    a[:, :, :3], b[:, :, :3], query.rgb, query.mask, tol=cm/100)
                    for cm in (10, 5)}
            per_view[query.uid] = view
        scores = {name: {tol: aggregate_views([v[name][tol] for v in per_view.values()])
                         for tol in ("10cm", "5cm")} for name in pairs}
        row = dict(self.records[i], scores=scores, lookahead=self.cfg.horizon if "future" in pairs else 0,
                   stage_hashes={k: v.fingerprint for k, v in states.items()},
                   intervention="all" if omit is None else list(drop), replay_exact=True,
                   null_exact=True, skip_hash=states["skip"].fingerprint,
                   replay_ms=1e3*(replayed-start), score_ms=1e3*(time.perf_counter()-replayed))
        if details:
            details = Path(details)
            details.mkdir(exist_ok=True, parents=True)
            with gzip.open(details / f"{i:05d}.json.gz", "wt", encoding="utf8") as f:
                json.dump(dict(event=row, views=per_view), f, allow_nan=False)
        return row

    def run(self, output, index=None, omit=None, details=None):
        if omit is not None and index is None:
            raise ValueError("Specify one event when selecting candidates")
        if index is not None and not 0 <= index < len(self.frames):
            raise ValueError("Invalid event")
        idx = range(len(self.frames)) if index is None else [index]
        report = {**self.meta, "events": [], "device": self.device,
                  "query_hashes": {q.uid: q.fingerprint for q in self.queries},
                  "config": asdict(self.cfg), "format": "splatgain-paired-1"}
        start = time.perf_counter()
        for i in idx:
            row = self.event(i, omit, details)
            report["events"].append(row)
            score = row["scores"]["paired"]["10cm"]["regions"]["full"]
            print(f"{self.seq.name} event={i:03d} frame={row['frame_id']} "
                  f"splats={row['points_after']} repaired={score['gain_count']} "
                  f"damaged={score['harm_count']} net={score['net_count']}", flush=True)
        report["offline_seconds"] = time.perf_counter()-start
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        save_json(output, report)
        return report
