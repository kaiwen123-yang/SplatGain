"""Does bypassing the existing B2 refill gate improve the next unseen view?"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_scale_replay import CLIPS, FACTOR, scaled, counts
from splatgain.b2.policy import Policy as B2
from splatgain.b3.policy import Policy
from splatgain.decision import transitions
from splatgain.real.mapping import State, apply_action, propose
from splatgain.real.metrics import _edges
from splatgain.real.replay import Replay
from splatgain.real.verify import load

SIMPLE, UNARY, FORCE, RISK = "top36_fill", "unary_fill", "interaction_fill", "b3_risk"
GATE = "route_interaction_fill"
METHODS = (SIMPLE, UNARY, FORCE, RISK)
WEIGHTS = {
    "b2/models/bonn_interaction.json": "1ddc2343344ce4fe52a114f58cf9d68c81a7bc36965d795b5c189c8f999d1b8c",
    "b3/models/bonn_risk.json": "8865ba80de230842c8786d618d73089edde596a2cbe2edc7f5360fadf6d74f6c",
}


def policies(scene):
    models = ROOT / "results/b3/models"
    arms = {k: Policy(k, models, scene) for k in (*METHODS, "b1", GATE) if k != UNARY}
    # B3's list of historical aliases excludes the B2-only unary ablation.
    arms[UNARY] = B2(UNARY, ROOT / "results/b2/models", "vista" if scene == "vista_b3" else scene)
    for key, value in arms[FORCE].params.items():
        np.testing.assert_array_equal(arms[UNARY].params[key], value)
    return arms


def changes(left, right):
    """First 36 IDs index the original peak pool, the suffix is shared refill."""
    if (len(left) != len(right) or len(left) < 36 or left[36:] != right[36:]
            or len(set(left)) != len(left) or len(set(right)) != len(right)):
        raise ValueError("Unequal budget, repeated ID or different refill")
    return len(set(left[:36]) - set(right[:36]))


def fixed(r, policies, frames, states, anchor):
    """Always reset to the same anchor path before each isolated intervention."""
    snapshots, events = [], []
    for i in range(1, len(frames)):
        f, old = frames[i], states[anchor][i - 1]
        a, pred = propose(old, f, r.cfg, r.mapper, return_prediction=True)
        if len(a["extra"]) != 48:
            raise ValueError("Unexpected peak count")
        ids, snapshots_here = {}, {}
        for name in (*METHODS, GATE):
            selected, points = policies[name].select_points(f, a, pred)
            ids[name] = selected.tolist()
            changes(ids[SIMPLE], ids[name])
            if name in (UNARY, FORCE, RISK) and not policies[name].used_model:
                raise ValueError("Expected an eligible neural decision")
            if i % 3 == 2 and name != GATE:
                snapshots_here[name] = apply_action(old, dict(a, extra=points), f, r.cfg, r.mapper)
        if i % 3 == 2:
            if anchor == SIMPLE and snapshots_here[SIMPLE].fingerprint != states[SIMPLE][i].fingerprint:
                raise ValueError("Factual checkpoint mismatch")
            snapshots.append(snapshots_here)
        events.append(dict(frame=f.uid, immediately_before_query=i % 3 == 2,
                           old=old.fingerprint, refill=ids[SIMPLE][36:],
                           gate_called=policies[GATE].used_model,
                           swaps_vs_simple={k: changes(ids[SIMPLE], ids[k]) for k in (*METHODS, GATE)},
                           force_vs_unary=changes(ids[UNARY], ids[FORCE])))
    return events, snapshots


def measure(r, snapshots, queries):
    rows = []
    for maps, q in zip(snapshots, queries, strict=True):
        images = {k: r.mapper(s.points, q.K, q.pose, q.size)[0][..., 4] for k, s in maps.items()}
        gt = q.depth.astype(float)
        valid = (gt > 0) & np.isfinite(gt)
        regions = dict(full=valid, object=valid & q.mask, edge=_edges(gt, valid, .1))
        row = dict(query=q.uid)
        for cm in (10, 5):
            table = row[str(cm)] = {}
            for region, mask in regions.items():
                details = table[region] = {}
                for k, x in [*[(m, SIMPLE) for m in METHODS], (FORCE, UNARY)]:
                    t = (transitions(images[x][mask], images[k][mask], gt[mask], cm / 100)
                         if mask.any() else np.zeros((4, 4), dtype=np.int64))
                    tag = k if x == SIMPLE else "force_vs_unary"
                    details[tag] = dict(**counts(t), near_change=int(t[:, 0].sum() - t[0].sum()))
        rows.append(row)
    return rows


def run_clip(scene, ref, work):
    path = work / CLIPS[scene]
    r = Replay(path / "sequence.json", path / "tx02", "cpu")
    source = ROOT / "results/real_v1/vista_report.json.gz" if scene == "vista" else path / "report02.json"
    if r.seq.sha != ref["manifest"] or load(source)["query_hashes"] != {q.uid: q.fingerprint for q in r.queries}:
        raise ValueError("Clip drift")
    base = ref["scale0256"]
    origin = r.frames[0].pose[:3, 3]
    frames = [scaled(f, origin) for f in r.frames]
    p = policies(scene)
    states, choices = {}, {}
    for m in (*METHODS, "b1"):
        state = State.empty()
        states[m], choices[m] = [], []
        for f in frames:
            state = p[m].update(state, f)
            states[m].append(state)
            choices[m].append(len(p[m].last_ids))
        if m in base["final_hash"] and state.fingerprint != base["final_hash"][m]:
            raise ValueError("Continuous endpoint drift")
    result = dict(selected_counts=choices, final_hash={m: s[-1].fingerprint for m, s in states.items()})
    queries = [scaled(q, origin) for q in r.queries]
    if [sum(f.time < q.time for f in frames) for q in queries] != list(range(3, len(frames) + 1, 3)):
        raise ValueError("Unexpected chronology")
    for anchor, key in ((SIMPLE, "fork_simple"), ("b1", "fork_b1")):
        events, snapshots = fixed(r, p, frames, states, anchor)
        result[key] = dict(events=events, views=measure(r, snapshots, queries))
    for key in ("prefix", "final"):
        snapshots = [{k: states[k][i if key == "prefix" else -1] for k in METHODS}
                     for i in range(2, len(frames), 3)]
        rows = result[key] = measure(r, snapshots, queries)
        for j, row in enumerate(rows):
            for cm in ("10", "5"):
                for region, values in row[cm].items():
                    previous = base[key][cm][region]["per_query"][j]
                    for k in (SIMPLE, RISK):
                        if values[k]["states"] != previous[k]["states"]:
                            raise ValueError("Reference readback mismatch")
    return result


def run(work):
    for path, expected in WEIGHTS.items():
        if sha256((ROOT / "results" / path).read_bytes()).hexdigest() != expected:
            raise ValueError("Weight drift")
    prior = load(ROOT / "results/s1/scale_replay.json")
    if prior["translation_scale"] != FACTOR:
        raise ValueError("Wrong pose treatment")
    clips = {}
    for name, reference in prior["clips"].items():
        d = clips[name] = run_clip(name, reference, work)
        for phase in ("fork_simple", "fork_b1", "prefix", "final"):
            rows = d[phase]["views"] if phase.startswith("fork") else d[phase]
            print(name, phase, {k: sum(v["10"]["full"][k]["net"] for v in rows)
                                for k in (*METHODS, "force_vs_unary")}, flush=True)
    return dict(translation_scale=FACTOR, weights_sha256=WEIGHTS, clips=clips,
                states=["near", "correct", "far", "miss"],
                comparison="against top36_fill except force_vs_unary. CPU. No fitting or latency claims.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    data = run(args.work)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
