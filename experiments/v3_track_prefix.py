"""C7P. On receiving a verified loop, refit only the reached graph and replay.

This is causal in sensor order. It is deliberately expensive. Its arrival
clock has no real-time deadline, and the replay count is reported explicitly.
"""
import argparse
from collections import defaultdict
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import setup, low
from experiments.s9_report import read, save
from experiments.v3_track import dump
from experiments.v3_tum_map import verify_track
from experiments.v3_tum_report import pool
from experiments.v3_track_anchor import evaluate
from splatgain.seedmap import SeedMap
from splatgain.stream import read_frames
from splatgain.v3.tum import pairs, role
from splatgain.v3_track_graph import Factor, solve


class PrefixGraph:
    """Incremental measurement archive. A pose is updated only by a reached edge."""
    def __init__(self):
        self.ids = {}
        self.predictions = []
        self.votes = []
        self.poses = []
        self.edges = []

    def push(self, i, prediction, voted, supporters):
        if self.ids and i <= self.ids_last:
            raise ValueError("need new keyframe")
        if supporters and (len(set(supporters)) != 2 or len(supporters) != 2):
            raise ValueError("expect two independent earlier anchors")
        if any(a not in self.ids for a in supporters):
            raise ValueError("future or missing anchor")
        if i % 8:
            raise ValueError("only map keyframes may enter graph")
        slot = len(self.predictions)
        self.ids[i] = slot
        self.ids_last = i
        if slot:
            odom = np.linalg.solve(self.predictions[-1], prediction)
            self.edges.append(Factor(slot-1, slot, odom, False))
            new = self.poses[-1] @ odom if len(self.edges) > slot else prediction
        else:
            new = prediction
        self.poses.append(new)
        self.predictions.append(prediction)
        self.votes.append(voted)
        for a in supporters:
            j = self.ids[a]
            self.edges.append(Factor(j, slot, np.linalg.solve(self.votes[j], voted), True))
        if supporters:
            self.poses, report = solve(self.predictions, self.edges)
            return report
        return None


def replay(root, source, packets):
    raw, loop = [verify_track(packets, read(source/arm/"track.csv")) for arm in ("C5", "C7")]
    groups = defaultdict(list)
    for r in read(source/"C7"/"events.csv"):
        if r["status"] in ("accepted", "support"):
            groups[int(r["index"])].append(int(r["anchor"]))
    graph = PrefixGraph()
    model = SeedMap(max_additions=3072)
    obs, queries, events, receipt = [], [], [], []
    for i, (t, d, line) in enumerate(packets):
        if role(i, 40) == "query":
            queries.append((i, copy(model)))
            continue
        if i % 8 or i not in raw:
            continue
        f = next(read_frames([line], root))
        part = low(f, raw[i])
        obs.append(replace(part, rgb=part.rgb.copy(), depth=part.depth.copy()))
        previous = len(graph.ids)
        voters = groups[i] if all(a in graph.ids for a in groups[i]) else []
        start = perf_counter()
        report = graph.push(i, raw[i], loop[i], voters)
        seconds = perf_counter()-start
        if report is not None:
            model = SeedMap(max_additions=3072)
            start = perf_counter()
            for view, pose in zip(obs, graph.poses, strict=True):
                model.update(replace(view, pose=pose))
            event = dict(index=i, refitted=len(obs), extra=previous, solve_s=seconds,
                         replay_s=perf_counter()-start, **report)
            events.append(event)
            print(event, flush=True)
        else:
            model.update(replace(obs[-1], pose=graph.poses[-1]))
        receipt.append(dict(index=i, T_wc=dump(graph.poses[-1])))
    return events, queries, model, receipt, graph


def run(root, source, device):
    out = source/"C7P"
    out.mkdir(exist_ok=False)
    packets, _ = pairs(root)
    events, queries, model, receipt, graph = replay(root, source, packets)
    save(out/"issued.csv", receipt)
    save(out/"revised.csv", [dict(index=i, T_wc=dump(graph.poses[k])) for i, k in graph.ids.items()])
    if events:
        save(out/"updates.csv", events)
    scores, missing = evaluate(root, packets, queries, model, "C7P", device)
    save(out/"scores.csv", scores)
    if missing:
        save(out/"missing.csv", missing)
    summaries = []
    for clock in ("arrival", "final"):
        block = [r for r in scores if r["clock"] == clock]
        edge = sum(r["edge_rays"] for r in block)
        good = sum(r["edge_ok2"] for r in block)
        summaries.append(dict(arm="C7P", clock=clock, device=device, attempted=(len(packets)+7)//8,
                              integrated=model.frames, updates=len(events), extra=sum(e["extra"] for e in events),
                              missing=len(missing), points=len(model.counts), edge_ok2_pct=100*good/edge if edge else "",
                              **pool(block)))
    save(out/"summary.csv", summaries)
    print(summaries, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    setup()
    run(args.root, args.source, args.device)
