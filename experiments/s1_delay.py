"""Separate fixed replay, re-selection and repeated B2 intervention over three writes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_gate import (SIMPLE, FORCE, CLIPS, FACTOR, WEIGHTS, changes, scaled,
                                 counts, policies)
from splatgain.decision import transitions
from splatgain.real.mapping import State, apply_action, propose
from splatgain.real.replay import Replay
from splatgain.real.verify import load


def choose(policy, frame, pool, pred):
    ids, pts = policy.select_points(frame, pool, pred)
    return dict(pool, extra=pts), ids.tolist()


def factual(r, frames, p, prior):
    states = [State.empty()]
    actions, alternatives = [], []
    for i, frame in enumerate(frames):
        old = states[-1]
        pool, pred = propose(old, frame, r.cfg, r.mapper, return_prediction=True)
        act, ids = choose(p[SIMPLE], frame, pool, pred)
        states.append(apply_action(old, act, frame, r.cfg, r.mapper))
        actions.append(act)
        if i % 3 == 2:
            event = prior["fork_simple"]["events"][i - 1]
            alt, other = choose(p[FORCE], frame, pool, pred)
            if (not p[FORCE].used_model or old.fingerprint != event["old"]
                    or frame.uid != event["frame"]
                    or changes(ids, other) != event["swaps_vs_simple"][FORCE]):
                raise ValueError("Initial intervention drift")
            alternatives.append(apply_action(old, alt, frame, r.cfg, r.mapper))
    if states[-1].fingerprint != prior["final_hash"][SIMPLE]:
        raise ValueError("Factual endpoint drift")
    return states, actions, alternatives


def score(depth, q, cm):
    pairs = {"direct": ("base", "fixed"), "reselection": ("fixed", "replan"),
             "repeat": ("replan", "force"), "total": ("base", "force")}
    result = {}
    for name, (a, b) in pairs.items():
        table = transitions(depth[a], depth[b], q.depth, cm / 100)
        result[name] = dict(**counts(table), near_change=int(table[:, 0].sum() - table[0].sum()))
    return result


def evaluate(r, maps, q):
    depth = {k: r.mapper(s.points, q.K, q.pose, q.size)[0][..., 4] for k, s in maps.items()}
    return {str(cm): score(depth, q, cm) for cm in (10, 5)}


def clip(work, scene, prior):
    path = work / CLIPS[scene]
    r = Replay(path / "sequence.json", path / "tx02", "cpu")
    source = ROOT / "results/real_v1/vista_report.json.gz" if scene == "vista" else path / "report02.json"
    if load(source)["query_hashes"] != {q.uid: q.fingerprint for q in r.queries}:
        raise ValueError("Query drift")
    origin = r.frames[0].pose[:3, 3]
    frames = [scaled(f, origin) for f in r.frames]
    queries = [scaled(q, origin) for q in r.queries]
    if [sum(f.time < q.time for f in frames) for q in queries] != list(range(3, len(frames)+1, 3)):
        raise ValueError("Chronology drift")
    p = policies(scene)
    states, actions, initial = factual(r, frames, p, prior)
    rows = []
    for j, (q, alt) in enumerate(zip(queries, initial, strict=True)):
        n = 3 * (j + 1)
        # At this instant, all three counterfactual continuations share one state.
        start = evaluate(r, dict(base=states[n], fixed=alt, replan=alt, force=alt), q)
        immediate = {cm: part["total"] for cm, part in start.items()}
        for cm, stat in immediate.items():
            if stat != prior["fork_simple"]["views"][j][cm]["full"][FORCE]:
                raise ValueError("Initial next-view effect drift")
        row = dict(write=frames[n-1].uid, query=q.uid, immediate=immediate)
        rows.append(row)
        if j + 1 == len(queries):
            continue
        fixed = replan = force = alt
        for k in range(n, n + 3):
            f = frames[k]
            fixed = apply_action(fixed, actions[k], f, r.cfg, r.mapper)
            replan = p[SIMPLE].update(replan, f)
            force = p[FORCE].update(force, f)
            if not p[FORCE].used_model:
                raise ValueError("Follow-up model inactive")
        maps = dict(base=states[n+3], fixed=fixed, replan=replan, force=force)
        row.update(follow=[f.uid for f in frames[n:n+3]], next_query=queries[j+1].uid,
                   old=evaluate(r, maps, q), new=evaluate(r, maps, queries[j+1]))
        for cm in ("10", "5"):
            baseline = prior["prefix"][j+1][cm]["full"][SIMPLE]["states"][1]
            full = row["new"][cm]["total"]
            if full["states"][1] - full["net"] != baseline:
                raise ValueError("Next-query baseline drift")
    return rows


def run(work):
    prior = load(ROOT / "results/s1/gate.json")
    weight = "b2/models/bonn_interaction.json"
    if (prior["translation_scale"] != FACTOR or prior["weights_sha256"][weight] != WEIGHTS[weight]
            or sha256((ROOT / "results" / weight).read_bytes()).hexdigest() != WEIGHTS[weight]):
        raise ValueError("Treatment or model drift")
    clips = {}
    for name, ref in prior["clips"].items():
        rows = clips[name] = clip(work, name, ref)
        for q in ("old", "new"):
            print(name, q, {k: sum(r[q]["10"][k]["net"] for r in rows[:-1])
                            for k in ("direct", "reselection", "repeat", "total")}, flush=True)
    return dict(translation_scale=FACTOR, weight_sha256=WEIGHTS[weight],
                scope="Simple-fill history, one forced interaction update, three follow-up writes.",
                terms="fixed-base, replan-fixed, force-replan, force-base",
                states=["near", "correct", "far", "miss"], clips=clips)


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
