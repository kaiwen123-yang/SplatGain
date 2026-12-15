"""Hold both write actions physically fixed across histories, then vary pre-write state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_attribution import (
    CLIPS, FACTOR, FORCE, SIMPLE, WEIGHTS, Map, Replay, State, changes, compare_states,
    effect, insert, load, plan, policies, render, scaled, step, tiled_proposal, transplant)

CASES = (("vista", "0048", "0011", 25, 31), ("vista_new", "0012", "0006", 4, 7))


def mix(states, mask):
    """Bits 1/2/4/8 pick topology with unmatched state, matched RGB, alpha, velocity."""
    topology = mask & 1
    fields = "".join(field for i, field in enumerate("cav", 1)
                     if ((mask >> i) & 1) != topology)
    return transplant(states[topology], states[1-topology], fields)


def run_case(args):
    work, spec, source, future = args
    scene, uid, target, short, long = spec
    path = work / CLIPS[scene]
    r = Replay(path / "sequence.json", path / "tx02", "cpu")
    origin = r.frames[0].pose[:3, 3]
    q = next(scaled(a, origin) for a in r.queries if a.uid == uid)
    frames = [scaled(f, origin) for f in r.frames if f.time < q.time]
    hi, lo = len(frames)-short, len(frames)-long
    at = next(i for i, f in enumerate(frames) if f.uid == target)
    if at + 1 == hi and future:
        raise ValueError("Duplicate post-write schedule")
    prior = [x for x in load(ROOT/"results/s1/attribution.json")["cases"]
             if x["scene"] == scene and x["query"] == uid and x["write"] == target]
    rules, states, actions = policies(scene), [], []
    for past in (0, 1):
        old = Map(State.empty(), np.empty(0, np.int64))
        for i, f in enumerate(frames[:at]):
            old = step(old, f, rules, past and i >= lo)[0]
        ref = next(x for x in prior if x["past"] == past)
        if old.state.fingerprint != ref["old"]:
            raise ValueError("Pre-intervention state drift")
        states.append(old)
        f = frames[at]
        pool, pred = tiled_proposal(old.state, f, r.cfg, rules[SIMPLE].render)
        pair = [plan(f, pool, pred, rules[k], k == FORCE) for k in (SIMPLE, FORCE)]
        if changes(pair[0].kept, pair[1].kept) != ref["swapped"]:
            raise ValueError("Wrong action pair")
        actions.append(pair)
    x, y = actions[source]
    rows = []
    for mask in range(16):
        old = mix(states, mask)
        direct = effect(q, render(r, q, insert(old, x)), render(r, q, insert(old, y)))
        a, b = (step(old, frames[at], rules, False, act)[0] for act in (x, y))
        immediate = effect(q, render(r, q, a), render(r, q, b))
        for j in range(at+1, len(frames)):
            active = future or j >= hi
            a = step(a, frames[j], rules, active)[0]
            b = step(b, frames[j], rules, active)[0]
        end = effect(q, render(r, q, a), render(r, q, b))
        if mask == 15 * source:
            original = next(c for c in prior if c["past"] == source and
                            (at + 1 == hi or c["future"] == future))
            if [a.state.fingerprint, b.state.fingerprint] != original["hashes"] or \
                    end != original["timeline"][-1]["live"]:
                raise ValueError("Natural-history endpoint drift")
        rows.append(dict(mask=mask, raw=direct, immediate=immediate, final=end))
    xor = [len(np.setxor1d(a.keys, b.keys)) for a, b in zip(*actions, strict=True)]
    print(scene, target, source, future, xor, [d["final"]["net"] for d in rows], flush=True)
    return dict(scene=scene, query=uid, write=target, source=source, future=future,
                pre=compare_states(*states), cross_action_xor=xor,
                move_count=[len(x.keys), len(y.keys)], rows=rows)


def run(work, workers):
    key = "b2/models/bonn_interaction.json"
    if sha256((ROOT/"results"/key).read_bytes()).hexdigest() != WEIGHTS[key]:
        raise ValueError("Changed network")
    jobs = [(work, s, source, future) for s in CASES for source in (0, 1)
            for future in ((0, 1) if s[0] == "vista" else (0,))]
    with ProcessPoolExecutor(workers) as pool:
        cases = list(pool.map(run_case, jobs))
    return dict(scale=FACTOR, cases=cases,
                bits="1 topology and native unmatched state, 2 matched RGB, 4 matched opacity, 8 matched velocity",
                scope="Offline paired edit transplant. Source pins both physical birth lists; future writes replan.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    result = run(args.work, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        json.dump(result, f, separators=(",",":"), allow_nan=False)
        f.write("\n")
