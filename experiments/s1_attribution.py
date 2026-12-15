"""Trace matched Gaussian identities through one conditional edit and its descendants."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "experiments")]
from experiments.s1_gate import CLIPS, FACTOR, FORCE, SIMPLE, WEIGHTS, changes, policies, scaled
from splatgain.b2.reallocate import tiled_proposal
from splatgain.decision import transitions
from splatgain.real.mapping import State, optimize
from splatgain.real.replay import Replay
from splatgain.real.verify import load
from s1_horizon import measure


@dataclass(frozen=True)
class Map:
    state: State
    keys: np.ndarray


@dataclass(frozen=True)
class Plan:
    points: np.ndarray
    keys: np.ndarray
    kept: list
    pool: np.ndarray


def ids(uid, base, extra):
    """Frame, type, linear pixel. Original and refill extras use the same kernel."""
    index = int(uid)
    pix = np.concatenate([base, extra]).astype(np.int64)
    if not 0 <= index < 2**31 or np.any((pix < 0) | (pix >= 2**31)):
        raise ValueError("Physical ID outside its bit field")
    pix[len(base):] += 1 << 31
    if np.unique(pix).size != pix.size:
        raise ValueError("Duplicate physical point")
    return (index << 32) + pix


def match(a, b):
    """Return paired positions, never assume that the storage orders match."""
    for s in (a, b):
        if len(s.keys) != len(s.state.points) or len(np.unique(s.keys)) != len(s.keys):
            raise ValueError("Missing or duplicate identities")
    _, i, j = np.intersect1d(a.keys, b.keys, assume_unique=True, return_indices=True)
    if not np.array_equal(a.state.points[i, :4], b.state.points[j, :4]):
        raise ValueError("Incompatible position or radius for a matched ID")
    return i, j


def transplant(target, donor, fields):
    i, j = match(target, donor)
    p, v = target.state.points.copy(), target.state.velocity.copy()
    if "c" in fields:
        p[i, 4:7] = donor.state.points[j, 4:7]
    if "a" in fields:
        p[i, 7] = donor.state.points[j, 7]
    if "v" in fields:
        v[i] = donor.state.velocity[j]
    return Map(State(p, v), target.keys)


def plan(f, pool, pred, policy, active):
    keep, points = policy.select_points(f, pool, pred)
    if bool(policy.used_model) != active:
        raise ValueError("Unexpected network activation")
    peaks = pool["peak_pixels"]
    tag = ids(f.uid, pool["base_pixels"], peaks[keep])
    return Plan(np.concatenate([pool["base"], points]), tag, keep.tolist(), peaks[:48])


def insert(m, action):
    return Map(m.state.add(action.points), np.concatenate([m.keys, action.keys]))


def step(m, f, rules, active, action=None):
    p = rules[FORCE if active else SIMPLE]
    if action is None:
        pool, pred = tiled_proposal(m.state, f, p.cfg, p.render)
        action = plan(f, pool, pred, p, active)
    raw = insert(m, action)
    return Map(optimize(raw.state, f, p.cfg, p.render), raw.keys), action


def render(r, q, m):
    return r.mapper(m.state.points, q.K, q.pose, q.size)[0][..., 4]


def effect(q, a, b):
    t = transitions(a, b, q.depth, .10)
    u = transitions(a, b, q.depth, .05)
    valid = q.mask & (q.depth > 0)
    z = q.depth[valid].astype(float)
    delta_obj = int((np.abs(b[valid] - z) <= .1).sum() - (np.abs(a[valid] - z) <= .1).sum())
    return dict(net=int(t[:, 1].sum()-t[1].sum()), net5=int(u[:, 1].sum()-u[1].sum()),
                gain=int(t[:, 1].sum()-t[1, 1]), harm=int(t[1].sum()-t[1, 1]),
                near=int(t[:, 0].sum()-t[0].sum()), obj=delta_obj)


def compare_states(a, b):
    i, j = match(a, b)
    p = np.abs(a.state.points[i, 4:]-b.state.points[j, 4:]).astype(float)
    v = np.abs(a.state.velocity[i]-b.state.velocity[j])
    return dict(common=len(i), only_simple=len(a.keys)-len(i), only_force=len(b.keys)-len(j),
                rgb_l1=float(p[:, :3].sum()), alpha_l1=float(p[:, 3].sum()), velocity_l1=float(v.sum()))


def hybrid(a, b, uid, mask):
    """Endpoint-only 2^3 readout. Native birth blocks keep their internal order."""
    # Bits 0 and 1 choose the source of initial and later births. Bit 2 chooses
    # opacity on common IDs. Exclusive points always retain native opacity.
    pieces, labels = [], []
    for group in (0, 1):
        s = b if mask & (1 << group) else a
        use = ((s.keys >> 32) > int(uid)) == bool(group)
        pieces.append(s.state.points[use])
        labels.append(s.keys[use])
    points = np.concatenate(pieces)
    temp = Map(State(points, np.zeros((len(points), 4))), np.concatenate(labels))
    return transplant(temp, b if mask & 4 else a, "a")


def compare_plan(a, b):
    def group(plan, extra):
        return plan.keys[((plan.keys >> 31) & 1) == extra]
    def xor(x, y):
        return len(np.setxor1d(x, y))
    return dict(pool_xor=xor(a.pool, b.pool), base_xor=xor(group(a, 0), group(b, 0)),
                extra_xor=xor(group(a, 1), group(b, 1)),
                simple_added=len(a.keys), force_added=len(b.keys))


def trial(work, scene, uid, short, long, target, past, future, deep):
    folder = work / CLIPS[scene]
    r = Replay(folder/"sequence.json", folder/"tx02", "cpu")
    source = ROOT/"results/real_v1/vista_report.json.gz" if scene == "vista" else folder/"report02.json"
    if load(source)["query_hashes"] != {q.uid: q.fingerprint for q in r.queries}:
        raise ValueError("Query drift")
    rules = policies(scene)
    origin = r.frames[0].pose[:3, 3]
    q = next(scaled(f, origin) for f in r.queries if f.uid == uid)
    frames = [scaled(f, origin) for f in r.frames if f.time < q.time]
    n = len(frames)
    lo, hi = n-long, n-short
    at = next(j for j, f in enumerate(frames) if f.uid == target)
    if not 0 < lo <= at < hi:
        raise ValueError("Out-of-window intervention")
    ref = next(d for d in load(ROOT/"results/s1/horizon.json")["clips"][scene] if d["query"] == uid)
    undo = next((d for d in load(ROOT/"results/s1/undo.json")["cases"]
                 if d["scene"] == scene and d["uid"] == uid), None)
    empty = Map(State.empty(), np.empty(0, np.int64))
    simple = [empty]
    for f in frames:
        simple.append(step(simple[-1], f, rules, False)[0])
    if simple[-1].state.fingerprint != ref["base_hash"]:
        raise ValueError("Simple path drift")
    m = simple[lo]
    for f in frames[lo:at]:
        m = step(m, f, rules, past)[0]
    f = frames[at]
    pool, pred = tiled_proposal(m.state, f, r.cfg, rules[SIMPLE].render)
    x, y = [plan(f, pool, pred, rules[key], key == FORCE) for key in (SIMPLE, FORCE)]
    flips = changes(x.kept, y.kept)
    raw = effect(q, render(r, q, insert(m, x)), render(r, q, insert(m, y)))
    a = first_a = step(m, f, rules, False, x)[0]
    b = first_b = step(m, f, rules, True, y)[0]
    fixed, reverse = b, a
    timeline, plans = [], []
    for j in range(at, n):
        f = frames[j]
        if j > at:
            active = j >= hi or future
            a, x = step(a, f, rules, active)
            b, y = step(b, f, rules, active)
            fixed = step(fixed, f, rules, active, x)[0]
            reverse = step(reverse, f, rules, active, y)[0]
            plans.append((f, active, x))
        za, zb = render(r, q, a), render(r, q, b)
        timeline.append(dict(frame=f.uid, plans=compare_plan(x, y), states=compare_states(a, b),
                             live=effect(q, za, zb), fixed=effect(q, za, render(r, q, fixed)),
                             reverse_fixed=effect(q, render(r, q, reverse), zb)))
    endpoint, ablation = {}, {}
    for mask in range(8):
        z = render(r, q, hybrid(a, b, target, mask))
        if mask in (0, 7):
            np.testing.assert_array_equal(z, za if mask == 0 else zb)
        endpoint[str(mask)] = effect(q, za, z)
    for tag, fields in (("reset_rgb", "c"), ("reset_opacity", "a"), ("reset_velocity", "v"),
                         ("reset_all", "cav"), ("common_only", "cav")):
        if not deep and tag not in ("reset_all", "reset_velocity"):
            continue
        state = (transplant(first_a, first_b, fields) if tag == "common_only"
                 else transplant(first_b, first_a, fields))
        replay = state
        for f, active, action in plans:
            state = step(state, f, rules, active)[0]
            replay = step(replay, f, rules, active, action)[0]
        ablation[tag] = dict(live=effect(q, za, render(r, q, state)),
                             fixed=effect(q, za, render(r, q, replay)))
    hashes, verified = [], []
    baseline = render(r, q, simple[-1])
    for use, state in enumerate((a, b)):
        mask = sum(int(past if j < at else future if j > at else use) << (j-lo) for j in range(lo, hi))
        record = dict(hash=state.state.fingerprint, scores=measure(r, q, state.state, baseline))
        hashes.append(record["hash"])
        original = undo["rows"].get(str(mask)) if undo else None
        if original is None and mask in (0, 2**(hi-lo)-1):
            original = ref[str(long if mask else short)]
        if original is not None and original != record:
            raise ValueError(f"Endpoint drift {scene} {uid} mask {mask}")
        verified.append(original is not None)
    print(scene, target, uid, int(past), int(future), timeline[-1]["live"]["net"],
          timeline[-1]["fixed"]["net"], [a["live"]["net"] for a in ablation.values()], flush=True)
    return dict(scene=scene, query=uid, write=target, short=short, long=long, past=int(past),
                future=int(future), deep=deep, old=m.state.fingerprint, swapped=flips,
                raw=raw, hashes=hashes, verified=verified, timeline=timeline,
                endpoint=endpoint, post_update=ablation)


def specs():
    # Cases selected in s1_undo and identical early windows on all three clips.
    windows = [("vista", "0048", 25, 31, ("0007","0009","0010","0011","0013","0014")),
               ("vista", "0044", 25, 31, ("0003","0005","0006","0007","0009","0010"))]
    windows += [(s, "0012", 4, 7, ("0003","0005","0006")) for s in ("vista_new","vista","vista_b3")]
    for scene, q, short, long, targets in windows:
        for t in targets:
            focus = q == "0048" and t == "0011"
            deep = focus or q == "0012" or (q == "0044" and t == "0006")
            for past, future in ([(0,0), (1,1), (0,1), (1,0)] if focus else [(0,0), (1,1)]):
                yield scene, q, short, long, t, past, future, deep


def execute(args):
    return trial(*args)


def run(work, workers):
    path = "b2/models/bonn_interaction.json"
    if sha256((ROOT/"results"/path).read_bytes()).hexdigest() != WEIGHTS[path]:
        raise ValueError("Weights changed")
    jobs = [(work, *s) for s in specs()]
    with ProcessPoolExecutor(workers) as pool:
        cases = list(pool.map(execute, jobs))
    return dict(scale=FACTOR, weights=WEIGHTS[path],
                id="within clip: frame, base/extra, integer 160x120 pixel",
                effect="force minus simple at one write, evaluated offline in the designated query",
                endpoint_bits="1 initial cohort, 2 later cohorts, 4 shared opacity",
                cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT/"work")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    result = run(args.work, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        json.dump(result, f, separators=(",",":"), allow_nan=False)
        f.write("\n")
