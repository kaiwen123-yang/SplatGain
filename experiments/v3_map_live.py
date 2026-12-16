"""Causal keyframe refinements that actually feed the next SeedMap match.

Update every 5 scheduled writes, before any held-out query is loaded. Compare
colour-only, D5, and D5 gated on a history frame excluded from the Adam step.
All outputs remain local and resume after the last committed map checkpoint.
"""
from argparse import ArgumentParser
from collections import deque
from hashlib import sha256
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.v3_map_fit import prepare, stamp
from experiments.v3_map_seed import (
    Tiled, SeedMap, arrays, checkpoint, inputs, pairs, queries, save, score_series, setup, low,
)
from splatgain.v3_map import Keyframes, parameters, render, schedule, snapshot


@torch.no_grad()
def cost(p, test):
    rgb, moment, alpha = render(p, test)
    valid = (test.z >= .12) & (test.z <= 8.)
    observed = alpha > .5
    error = (moment/alpha.clamp_min(.15)-test.z).abs()
    penalty = torch.where(observed, error.clamp_max(.30), .30)
    geom = (penalty*valid).sum()/valid.sum().clamp_min(1)
    return float(geom), float((rgb-test.rgb).square().mean())


@torch.no_grad()
def select(current, proposal, test):
    """Keep one past view fixed. Require non-increasing RGB and depth cost."""
    g0, c0 = cost(current, test)
    for beta in (1., .25):
        candidate = {k: torch.lerp(x, proposal[k], beta) for k, x in current.items()}
        candidate["quat"] = F.normalize(candidate["quat"], dim=-1)
        geom, color = cost(candidate, test)
        if geom <= g0 and color <= c0:
            return candidate, beta, geom-g0, color-c0
    return current, 0., 0., 0.


def refine(model, history, arm, steps):
    # The middle history frame is not used as a fitting camera. It can have
    # contributed to earlier seed fusion; it is not an independent test.
    views = list(history)
    check = views.pop(len(views)//2)
    if not views:
        return model, 0., 0., 0.
    window = Keyframes.from_frames(views)
    solver, counts, _, _ = prepare(model, window, 1 if arm == "L1" else 5)
    for batch in schedule(views, steps):
        loss = solver.step(window.sample(batch))
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite window")
    p, beta, dg, dc = solver.p, 1., "", ""
    if arm == "L5V":
        p, beta, dg, dc = select(parameters(model), p, Keyframes.from_frames([check]))
        if not beta:
            return model, beta, dg, dc
    return snapshot(model, p, counts, fixed_rotation=arm == "L1"), beta, dg, dc


def history_digest(views, steps):
    h = sha256(str(steps).encode())
    for i, frame in views:
        h.update(str(i).encode())
        h.update((frame.fingerprint if frame else "missing").encode())
    return h.hexdigest()


def live(views, end, arm, folder, steps, token):
    """Atomic journal records the newest durable checkpoint and all decisions."""
    folder.mkdir(parents=True, exist_ok=True)
    journal = folder/"journal.json"
    if journal.exists():
        state = json.loads(journal.read_text())
        if state["token"] != token or state["arm"] != arm:
            raise ValueError("different replay configuration")
        events = state["events"]
        start = len(events)
        model = SeedMap.load(folder/state["checkpoint"])
        if model.fingerprint != state["sha"]:
            raise ValueError("stale published state")
    else:
        events, start, model = [], 0, SeedMap(max_additions=3072)
    history = deque((f for _, f in views[:start] if f), maxlen=12)
    for j, (i, frame) in enumerate(views[start:], start+1):
        begin = stamp()
        integrated = frame is not None
        step = dict(added=0, matched=0)
        if integrated:
            step = model.update(low(frame, frame.pose))
            history.append(frame)
        scheduled = j % 5 == 0 or j == len(views)
        beta, dg, dc = 0., "", ""
        if scheduled and integrated and arm != "L0":
            model, beta, dg, dc = refine(model, history, arm, steps)
        elapsed = (stamp()-begin)*1000
        events.append(dict(arm=arm, index=i, integrated=int(integrated), matched=step["matched"],
                           added=step["added"], points=len(model.counts), scheduled=int(scheduled),
                           fraction=beta, verified_dz=dg, verified_rgb=dc, ms=elapsed))
        if scheduled:
            name = f"arrival_{i+7}.npz" if i+7 < end else "end.npz"
            path = folder/name
            if path.exists():
                path.rename(path.with_suffix(f".partial{path.stat().st_mtime_ns}"))
            checkpoint(path, model)
            pending = journal.with_suffix(".pending")
            pending.write_text(json.dumps(dict(arm=arm, token=token, sha=model.fingerprint,
                                                   events=events, checkpoint=name)))
            pending.replace(journal)
    checkpoint(folder/"final.npz", model)
    print("sealed", arm, len(model.counts), sum(float(e["fraction"]) > 0 for e in events), flush=True)
    return events


def run(root, track, folder, arms, steps):
    packets, _ = pairs(root)
    views = list(inputs(root, packets, track))
    fingerprint = history_digest(views, steps)
    rows = []
    for arm in arms:
        rows += live(views, len(packets), arm, folder/arm, steps, fingerprint)
    save(folder/"events.csv", rows)
    engine = Tiled("cuda")
    final = {a: arrays(SeedMap.load(folder/a/"final.npz")) for a in arms}
    # No acquisition of query pixels until every policy's write is sealed.
    def series():
        for i, view in queries(root, packets):
            arrival = {a: arrays(SeedMap.load(folder/a/f"arrival_{i}.npz")) for a in arms}
            yield i, view, {**{a+"_arr": s for a, s in arrival.items()},
                            **{a+"_end": s for a, s in final.items()}}
    score_series(engine, series(), folder, "live")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--track", type=Path)
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--arms", nargs="+", choices=("L0", "L1", "L5", "L5V"),
                   default=["L0", "L1", "L5", "L5V"])
    p.add_argument("--steps", type=int, default=4)
    a = p.parse_args()
    if a.steps < 1 or a.arms[0] != "L0" or len(set(a.arms)) != len(a.arms):
        p.error("use positive steps and distinct arms starting with L0")
    setup()
    run(a.root, a.track, a.folder, a.arms, a.steps)
