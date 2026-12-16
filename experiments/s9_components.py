"""Replay the four components of one sealed S8 write on independent real prefixes.

The sixteen rows of a prefix switch on/off camera, normal, tangential scale
and the local birth choice. Off means standard, including both birth groups.
Neither correspondences nor any other parameter are re-optimized.
"""
import argparse
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import ROOMS, Tiled, digest, inputs, low, readout, score, setup, write
from experiments.s8_horizon import system
from experiments.s8_reassociate import apply_plan, freeze, load_plans


def switched(choice, mask):
    if mask not in range(16):
        raise ValueError("expected a four-bit mask")
    x = choice.x.copy()
    if not mask & 1:
        x[:6] = 0
    if not mask & 2:
        x[6] = 0
    if not mask & 4:
        x[7] = 0
    return replace(choice, x=x, action=choice.action if mask & 8 else 3)


def contributions(values):
    """Shapley allocation in ray counts, averaging over all 24 insertion orders."""
    from math import comb
    if set(values) != set(range(16)):
        raise ValueError("incomplete subset table")
    return [sum((values[m | bit]-values[m])/(4*comb(3, m.bit_count()))
                for m in range(16) if not m & bit) for bit in (1, 2, 4, 8)]


def run(work, room, source):
    items = inputs(work, room)
    s = system()
    plans = load_plans(source/f"joint_{room}.csv")
    # Seal all prefixes before opening query channels.
    frozen = []
    for t, f in enumerate(items):
        before = copy(s.mapper)
        row = s.push(f)
        if not row["committed"]:
            raise ValueError("lost track")
        if t%3 != 2:
            continue
        view = low(f, np.asarray(row["pose"]))
        plan = freeze(before, view)
        surf, match, birth, group, _ = plan
        choice, candidate, state = plans[t, 0, "branch"]
        if digest(np.arange(len(before.counts)), *match[:2], birth, group, surf, view.pose) != candidate:
            raise ValueError(f"candidate drift at {room}/{t}")
        for mask, ref in [(0, plans[t, 0, "standard"][2]), (15, state)]:
            if apply_plan(before, view, plan, switched(choice, mask))[0].fingerprint != ref:
                raise ValueError(f"endpoint drift at {room}/{t}/{mask}")
        frozen.append((before, view, plan, choice))
    seq, pose = readout(work, room, items)
    render = Tiled("cpu")
    rows, allocation = [], []
    for i, (q, (before, view, plan, choice)) in enumerate(zip(seq.scoring(), frozen, strict=True)):
        if sum(f.time < q.time for f in items) != 3*i+3:
            raise ValueError("query clock")
        cache, scores = {}, []
        for mask in range(16):
            m = apply_plan(before, view, plan, switched(choice, mask))[0]
            state = m.fingerprint
            if state not in cache:
                cache[state] = score(m, pose(q.pose), q, render)
            metrics, ok = cache[state]
            if not mask:
                base = ok
            diff = ok-base
            scores.append(metrics)
            rows.append(dict(room=room, query=q.uid, mask=mask, state=state,
                             repair=int((diff>0).sum()), harm=int((diff<0).sum()), **metrics))
        for k in ("all_ok10", "all_ok5", "all_ok2", "all_miss", "all_near", "obj_ok10", "edge_ok10"):
            if scores[0][k] == "":
                continue
            delta = {m:r[k]-scores[0][k] for m,r in enumerate(scores)}
            parts = contributions(delta)
            if abs(sum(parts)-delta[15]) > 1.e-7:
                raise ValueError("non-additive allocation")
            allocation.append(dict(room=room, query=q.uid, metric=k, net=delta[15],
                                  **{key:round(v,6) for key,v in zip(
                                      ("camera","normal","scale","birth"),parts)}))
        print(room, q.uid, len(cache), flush=True)
    return rows, allocation


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT/"results/s8")
    p.add_argument("--work", type=Path, default=ROOT/"work")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("rooms", nargs="+", choices=ROOMS)
    args = p.parse_args()
    setup()
    for name in args.rooms:
        paths = [args.folder/f"{tag}_{name}.csv" for tag in ("components", "allocation")]
        if any(path.exists() for path in paths):
            p.error("new receipts required")
        for path, rows in zip(paths, run(args.work, name, args.source), strict=True):
            write(path, rows)
