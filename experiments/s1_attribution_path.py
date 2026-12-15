"""Retain the forced decisions through j only, then replay the control's actual suffix."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_attribution import (
    CLIPS, FACTOR, FORCE, SIMPLE, Map, Plan, Replay, State, compare_plan, effect, load, plan,
    policies, render, scaled, step, tiled_proposal)
from experiments.s1_attribution_cross import CASES, mix


def splice(base, extra):
    """Combine two recorded birth blocks only if they don't claim a pixel twice."""
    b = ((base.keys >> 31) & 1) == 0
    e = ((extra.keys >> 31) & 1) == 1
    keys = np.concatenate([base.keys[b], extra.keys[e]])
    if len(np.unique(keys & (2**31-1))) != len(keys):
        return None
    return Plan(np.concatenate([base.points[b], extra.points[e]]), keys, extra.kept, extra.pool)


def base_switches(r, f, a, b, x, y):
    u, v = (p.keys[((p.keys >> 31) & 1) == 0] & (2**31-1) for p in (x, y))
    img_a, img_b = (r.mapper(m.state.points, f.K, f.pose, f.size)[0] for m in (a, b))
    rows = []
    for p in np.setxor1d(u, v):
        row, col = divmod(int(p), f.size[1])
        stamps = [float(img[row, col, 3]) for img in (img_a, img_b)]
        if [z < r.cfg.q for z in stamps] != [p in u, p in v]:
            raise ValueError("Opacity and actual base births disagree")
        rows.append(dict(x=col, y=row, opacity=stamps, added="A" if p in u else "B"))
    return rows


def suffix_effects(args):
    work, spec, context, flip_velocity = args
    scene, uid, target, short, long = spec
    path = work / CLIPS[scene]
    r = Replay(path / "sequence.json", path / "tx02", "cpu")
    origin = r.frames[0].pose[:3, 3]
    q = next(scaled(a, origin) for a in r.queries if a.uid == uid)
    frames = [scaled(f, origin) for f in r.frames if f.time < q.time]
    hi, lo = len(frames)-short, len(frames)-long
    at = next(i for i, f in enumerate(frames) if f.uid == target)
    rules, histories = policies(scene), []
    for past in (0, 1):
        old = Map(State.empty(), np.empty(0, np.int64))
        for i, f in enumerate(frames[:at]):
            old = step(old, f, rules, past and i >= lo)[0]
        histories.append(old)
    f = frames[at]
    old = histories[context]
    pool, pred = tiled_proposal(old.state, f, r.cfg, rules[SIMPLE].render)
    acts = [plan(f, pool, pred, rules[k], k == FORCE) for k in (SIMPLE, FORCE)]
    if flip_velocity:
        old = mix(histories, 8)
    a = b = old
    trajectory = []
    for j in range(at, len(frames)):
        active = context or j >= hi
        if j == len(frames)-1:
            before_a, before_b = a, b
        a, x = step(a, frames[j], rules, active, acts[0] if j == at else None)
        b, y = step(b, frames[j], rules, active, acts[1] if j == at else None)
        trajectory.append((frames[j], x, y, b))
    za = render(r, q, a)
    rows, prev = [], 0
    for k, (f, x, y, m) in enumerate(trajectory):
        # No post-k candidate recomputation. Optimizer state continues from m.
        branch = m
        for follow, fixed, _, _ in trajectory[k+1:]:
            branch = step(branch, follow, rules, False, fixed)[0]
        e = effect(q, za, render(r, q, branch))
        rows.append(dict(last_live=f.uid, change=e["net"]-prev, cumulative=e,
                         plan=compare_plan(x, y)))
        prev = e["net"]
    # Post-hoc split of the last recorded change at the same forced pre-final map.
    f, x, y, _ = trajectory[-1]
    switches = base_switches(r, f, before_a, before_b, x, y)
    last = {}
    for label, base, extra in (("AA", x, x), ("BA", y, x), ("AB", x, y), ("BB", y, y)):
        action = splice(base, extra)
        if action is None:
            last[label] = None
            continue
        terminal = step(trajectory[-2][-1], f, rules, False, action)[0]
        last[label] = effect(q, za, render(r, q, terminal))
    if last["AA"] != rows[-2]["cumulative"] or last["BB"] != rows[-1]["cumulative"]:
        raise ValueError("Last-action reconstruction mismatch")
    if not flip_velocity:
        prior = next(c for c in load(ROOT/"results/s1/attribution.json")["cases"]
                     if c["scene"] == scene and c["query"] == uid and c["write"] == target
                     and c["past"] == context and c["future"] == context)
        if ([a.state.fingerprint, b.state.fingerprint] != prior["hashes"]
                or rows[0]["cumulative"] != prior["timeline"][-1]["fixed"]
                or rows[-1]["cumulative"] != prior["timeline"][-1]["live"]):
            raise ValueError("Natural branch drift")
    else:
        prior = next(c for c in load(ROOT/"results/s1/attribution_cross.json")["cases"]
                     if c["scene"] == scene and c["source"] == c["future"] == 0)
        if rows[-1]["cumulative"] != prior["rows"][8]["final"]:
            raise ValueError("Velocity intervention drift")
    print(scene, target, context, flip_velocity, [r["change"] for r in rows], flush=True)
    return dict(scene=scene, query=uid, write=target, context=context,
                exchange_prior_velocity=flip_velocity, rows=rows, last_base_extra=last,
                last_base_switches=switches)


def run(work, workers):
    specs = (*CASES, ("vista_new", "0012", "0003", 4, 7))
    jobs = [(work, spec, k, False) for spec in specs for k in (0, 1)]
    jobs.append((work, CASES[0], 0, True))
    with ProcessPoolExecutor(workers) as pool:
        cases = list(pool.map(suffix_effects, jobs))
    return dict(scale=FACTOR, cases=cases,
                scope="Chronological fixed-suffix replacement at the terminal query, not a unique allocation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output")
    data = run(args.work, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
