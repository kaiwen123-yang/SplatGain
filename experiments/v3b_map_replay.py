"""Sensor-only causal keyframe map updates. No scoring camera or query reads."""
from argparse import ArgumentParser
from collections import deque
from copy import copy
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import torch

from experiments.v3_map_seed import SeedMap, checkpoint, inputs, low, pairs, save, setup
from experiments.v3_map_live import history_digest
from experiments.v3_map_fit import prepare
from splatgain.v3_map import Keyframes, schedule, snapshot
from splatgain.v3b_map_guard import review


def split_views(history):
    """Reserve three earlier witnesses for all policies, never the newest pair."""
    past = list(history)
    idx = np.linspace(0, len(past)-3, min(3, len(past)-2), dtype=int)
    held = [past[j] for j in idx]
    return [f for j, f in enumerate(past) if j not in idx], held


def propose(model, fit, steps):
    window = Keyframes.from_frames(fit)
    solver, counts, _, _ = prepare(model, window, 5)
    for batch in schedule(fit, steps):
        value = solver.step(window.sample(batch))
        if not torch.isfinite(value):
            raise FloatingPointError("invalid objective")
    return snapshot(model, solver.p, counts)


def isolate(initial, selected, mode):
    """Independent-policy intervention after eligibility, before publication."""
    if mode == "review":
        return selected
    if not np.array_equal(initial.counts, selected.counts):
        raise ValueError("interventions require unchanged topology")
    state = copy(selected)
    if mode == "locked":
        state.field = replace(selected.field, center=initial.field.center)
    elif mode == "centre":
        state.field = replace(initial.field, center=selected.field.center)
    else:
        raise ValueError("unknown field intervention")
    return state


def replay(views, end, arm, out, steps, digest):
    out.mkdir(parents=True, exist_ok=True)
    ledger = out/"sealed.json"
    if ledger.exists():
        prior = json.loads(ledger.read_text())
        if prior["input"] != digest or prior["arm"] != arm:
            raise ValueError("replay input changed")
        if SeedMap.load(out/"end.npz").fingerprint != prior["output"]:
            raise ValueError("replay output changed")
        return
    # Interrupted runs remain accessible. Start again from this arm's empty map.
    if any(out.iterdir()):
        out.rename(out.with_name(out.name+f".partial{out.stat().st_mtime_ns}"))
        out.mkdir()
    model = SeedMap(max_additions=3072)
    history = deque(maxlen=12)
    pending, rows, windows = None, [], 0
    for j, (i, f) in enumerate(views, 1):
        t0 = perf_counter()
        event = dict(arm=arm, index=i, integrated=int(f is not None), stage="none", source="",
                     fit="", validation="", delta_points=0, matched=0, added=0, points=len(model.counts),
                     reviewed=0, accepted=0, reverted=0, unsupported=0, witnesses=0, approved_drop=0, approved_split=0, ms=0.)
        if f is not None:
            if pending is not None:
                parent, trial, witnesses, index = pending
                if parent is not model or index >= i:
                    raise RuntimeError("invalid delayed parent")
                model, _, stats = review(model, trial, None, [*witnesses, f])
                event.update(stage="delayed", source=index, validation=" ".join(
                    x.uid for x in [*witnesses, f]), **stats)
                pending = None
            step = model.update(low(f, f.pose))
            event.update(matched=step["matched"], added=step["added"], points=step["points"])
            history.append(f)
            if arm != "base" and j % 5 == 0 and len(history) >= 5:
                fit, held = split_views(history)
                edit = propose(model, fit, steps)
                windows += 1
                event.update(fit=" ".join(x.uid for x in fit))
                if arm == "delay":
                    pending = model, edit, held, i
                    if event["stage"] == "none":
                        event["stage"] = "pending"
                elif arm in ("review", "locked", "centre"):
                    selected, _, stats = review(model, edit, None, held)
                    model = isolate(model, selected, arm)
                    event.update(stage="review", source=i, validation=" ".join(x.uid for x in held), **stats)
                elif arm == "direct":
                    model = edit
                    event.update(stage="direct", source=i, accepted=len(model.counts))
                else:
                    raise ValueError(arm)
        event["ms"] = 1000*(perf_counter()-t0)
        rows.append(event)
        if i+7 < end and (i+8) % 40 == 0:
            checkpoint(out/f"arrival_{i+7}.npz", model)
    if not len(model.counts):
        raise ValueError("no accepted frames")
    checkpoint(out/"end.npz", model)
    summary = dict(input=digest, output=model.fingerprint, arm=arm, planned=len(views),
                   written=model.frames, points=len(model.counts), windows=windows,
                   unverified_tail=int(pending is not None), steps=steps)
    save(out/"events.csv", rows)
    save(out/"summary.csv", [summary])
    temp = ledger.with_suffix(".part")
    temp.write_text(json.dumps(summary))
    temp.replace(ledger)
    print(summary, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--track", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--arms", nargs="+", default=["base", "direct", "review", "delay"])
    args = p.parse_args()
    setup()
    torch.cuda.set_per_process_memory_fraction(.09)
    packets, _ = pairs(args.root)
    views = list(inputs(args.root, packets, args.track))
    uid = history_digest(views, args.steps)
    for arm in args.arms:
        replay(views, len(packets), arm, args.folder/arm, args.steps, uid)
