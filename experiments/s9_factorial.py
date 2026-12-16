"""Repeated, sensor-only S8 controls. Vary local births, reassociation and pose handoff.

Every arm has its own history. pose_on reuses the pose_off *fit* on a given
prefix, changing only the requested write. Later prefixes can differ. Timers
include the shared S8 solver menu, not the cost of deploying a single solver.
The held images and S8 receipts are used only after sealing the trajectories.
"""
from argparse import ArgumentParser
from copy import copy
import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import (ROOMS, Tiled, error, inputs, links, low, make,
                                  readout, score, setup, write)
from experiments.s8_horizon import system
from experiments.s8_reassociate import (adjust, center, commit, freeze, labels,
                                        matches, pick)
from splatgain.real.sequence import digest
from splatgain.window import ACTIONS, UNITS, camera


@dataclass(frozen=True)
class Arm:
    method: str
    refresh: bool = False
    propagate: bool = False

    @property
    def name(self):
        if self.method == "standard":
            return "standard"
        return "_".join((self.method, "refresh" if self.refresh else "frozen",
                         "pass" if self.propagate else "reset"))

    def select(self, choices):
        # The fit loss describes the original action only. Never reuse it as
        # the loss for the all-on intervention or reassociated support.
        if self.method in ("pose_off", "pose_on"):
            fit = choices["pose"]
            if fit.action or np.any(fit.x[6:]):
                raise ValueError("expected pose alone with no local births")
            return fit, 3 if self.method == "pose_on" else 0
        fit = choices[self.method]
        return fit, fit.action


METHODS = ("pose_off", "pose_on", "sequential", "profile", "all_refit", "branch")
ARMS = [Arm("standard")] + [Arm(method, refresh, propagate) for method in METHODS
                           for refresh in (False, True) for propagate in (False, True)]
S8 = {"standard": "standard", "branch_frozen_reset": "reset",
      "branch_frozen_pass": "branch", "branch_refresh_pass": "refresh",
      "profile_frozen_pass": "profile", "sequential_frozen_pass": "sequential"}


def materialize(before, view, plan, x, action, refresh):
    """Preserve the original depth cut and old-surface membership as in S8."""
    members, match, birth, group, cut = plan
    moved = adjust(before, members, x)
    fit = replace(view, pose=camera(view.pose, x))
    bits = ACTIONS[action]

    def selected(groups):
        return (groups < 0) | bits[groups].astype(bool)

    original = birth[selected(group)]
    if refresh:
        match = matches(moved, fit)
        birth = pick(match[2], moved.max_additions, 0)
        group, _ = labels(fit, birth, center(fit), cut)
    use = selected(group)
    add = birth[use]
    model = commit(moved, fit, match, add)
    counts = [int(np.sum(use & (group == k))) for k in (0, 1)]
    info = dict(requested=action, executed=int(counts[0] > 0)+2*int(counts[1] > 0),
                added0=counts[0], added1=counts[1], outside=int(np.sum(group < 0)),
                initial=len(original), actual=len(add),
                common=len(np.intersect1d(original, add)), matched=len(match[0]),
                match_id=digest(*match[:2]), birth_id=digest(add),
                source_id=digest(birth, group), surface_id=digest(np.flatnonzero(members)))
    if len(model.counts)-len(before.counts) != sum(counts)+info["outside"]:
        raise ValueError("unaccounted birth")
    return model, fit.pose, info


def matrix(T):
    return json.dumps(T.tolist(), separators=(",", ":"), allow_nan=False)


def replay(items, arm, render):
    """Seal all writes before scoring. Each snapshot is immutable under SeedMap.update."""
    if not items or len(items) % 3:
        raise ValueError("expected complete batches of three")
    stream = system()
    snapshots = []
    push_ms = 0.
    for t, f in enumerate(items):
        if t % 3 == 2:
            before = copy(stream.mapper)
            previous = stream.tracker.pose.copy()
        start = perf_counter()
        row = stream.push(f)
        push_ms += 1000*(perf_counter()-start)
        if not row["committed"]:
            raise RuntimeError(f"input {t}, {arm.name}: {row['status']}")
        if t % 3 != 2:
            continue
        T = np.asarray(row["pose"])
        view = low(f, T)
        start = perf_counter()
        if arm.method == "standard":
            plan = freeze(before, view)
            x = np.zeros(8)
            fit_action, action, cost = "", 3, ""
            evaluations = 0
        else:
            w, choices, meta = make(before, view, low(items[t-1], previous),
                                    links(items[t-1], f, previous),
                                    np.arange(len(before.counts)), render, 2)
            _, cut = labels(view, w.new, center(view))
            plan = w.surface, w.match, w.new, w.labels, cut
            fit, action = arm.select(choices)
            x, fit_action, cost = fit.x, fit.action, fit.loss
            evaluations = meta["evaluations"]
        solve_ms = 1000*(perf_counter()-start)
        start = perf_counter()
        model, writer, receipt = materialize(before, view, plan, x, action, arm.refresh)
        if arm.propagate:
            stream.tracker.pose = writer.copy()
        commit_ms = 1000*(perf_counter()-start)
        if arm.method == "standard" and model.fingerprint != stream.mapper.fingerprint:
            raise ValueError("reconstructed standard update differs")
        stream.mapper = model
        anchor = stream.tracker.pose.copy()
        members, match, birth, group, _ = plan
        proposal = digest(np.arange(len(before.counts)), *match[:2], birth, group, members, T)
        event = dict(arm=arm.name, step=t, uid=f.uid, timestamp=f.time,
                     input_id=digest(f.K, f.depth, f.rgb), before=before.fingerprint,
                     proposal=proposal, fit_action=fit_action, fit_cost=cost, **receipt,
                     state=model.fingerprint, points=len(model.counts),
                     raw_pose=matrix(T), write_pose=matrix(writer), anchor_pose=matrix(anchor),
                     **{f"x{i}":v for i,v in enumerate(x*UNITS)},
                     evaluations=evaluations, batch_push_ms=push_ms,
                     menu_or_freeze_ms=solve_ms, rewrite_ms=commit_ms)
        snapshots.append((copy(model), writer, anchor, event))
        push_ms = 0.
    return snapshots


def validate(runs):
    """Only the initial intervention must be paired across different histories."""
    first = [run[0][3] for run in runs.values()]
    for k in ("before", "proposal"):
        if len({r[k] for r in first}) != 1:
            raise ValueError("different first " + k)
    for i in range(len(runs["standard"])):
        rows = [run[i][3] for run in runs.values()]
        if len({(r["input_id"], r["uid"], r["timestamp"]) for r in rows}) != 1:
            raise ValueError("different input")
    for arm in ARMS[1:]:
        a = runs[arm.name][0][3]
        b = runs[replace(arm, propagate=not arm.propagate).name][0][3]
        if a["state"] != b["state"] or a["write_pose"] != b["write_pose"]:
            raise ValueError("handoff changed current write")
        if arm.method == "pose_on":
            c = runs[replace(arm, method="pose_off").name][0][3]
            if a["write_pose"] != c["write_pose"] or a["match_id"] != c["match_id"]:
                raise ValueError("birth intervention changed fit or matches")


def run(args, room):
    items = inputs(args.work, room)
    render = Tiled("cpu", blur_var=.09/16)
    runs = {}
    for arm in ARMS:
        runs[arm.name] = replay(items, arm, render)
        print(room, arm.name, "sealed", flush=True)
    validate(runs)
    seq, pose = readout(args.work, room, items)
    backend = Tiled(args.device)
    with (args.source/f"repeated_{room}.csv").open(encoding="utf8") as f:
        previous = {(int(r["step"]), r["arm"]):r["state"] for r in csv.DictReader(f)
                    if r["clock"] == "arrival"}
    events, scores = [], []
    for i, q in enumerate(seq.scoring()):
        t = 3*i+2
        if sum(f.time < q.time for f in items) != t+1:
            raise ValueError("incorrect scoring clock")
        target = pose(np.asarray(seq.maps[t]["T_wc"]))
        for name, series in runs.items():
            _, writer, anchor, event = series[i]
            d, r = error(writer, target)
            a, b = error(anchor, target)
            parity = int(event["state"] == previous[t, S8[name]]) if name in S8 else ""
            events.append(dict(room=room, **event, write_mm=d, write_mrad=r,
                               anchor_mm=a, anchor_mrad=b, matches_s8=parity))
        for clock, index in (("arrival", i), ("final", -1)):
            cache = {}
            for name, series in runs.items():
                model, _, _, event = series[index]
                state = event["state"]
                if state not in cache:
                    cache[state] = score(model, pose(q.pose), q, backend)
                metrics, good = cache[state]
                if name == "standard":
                    base = good
                diff = good-base
                scores.append(dict(room=room, arm=name, step=t, query=q.uid, clock=clock,
                                   map_step=event["step"], state=state, points=event["points"],
                                   repair=int((diff>0).sum()), harm=int((diff<0).sum()), **metrics))
    mismatches = sum(row["matches_s8"] == 0 for row in events)
    print(room, "S8 state mismatches:", mismatches, flush=True)
    return events, scores


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT/"work")
    p.add_argument("--source", type=Path, default=ROOT/"results/s8")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("rooms", nargs="+", choices=ROOMS)
    args = p.parse_args()
    setup()
    for room in args.rooms:
        paths = [args.folder/f"{tag}_{room}.csv" for tag in ("events", "scores")]
        if any(path.exists() for path in paths):
            p.error("choose a new receipt directory")
        for path, rows in zip(paths, run(args, room), strict=True):
            write(path, rows)
