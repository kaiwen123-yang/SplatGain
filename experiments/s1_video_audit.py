"""Replay four fixed policies and compare each query at arrival and after the clip."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.b3.policy import Policy
from splatgain.decision import CORRECT, _states, transitions
from splatgain.real.mapping import State, apply_action
from splatgain.real.metrics import _edges
from splatgain.real.replay import Replay
from splatgain.real.verify import load


CLIPS = dict(bonn="real/bonn", vista="real/vista", vista_new="b2/extra/vista_new",
             vista_b3="b3/extra/vista_b3")
METHODS = ("b1", "top36_fill", "route_interaction_fill", "b3_risk")


def section_checks():
    """Resample the same 256 profiles for both methods, preserving the four strata."""
    summaries = {}
    for name in ("section", "factors"):
        experiment = load(ROOT / "results/s1" / (name + ".json"))
        rows = experiment["rows"]
        errors = {}
        for key, row in rows.items():
            e = np.asarray(row["sq_errors"]) * 1e6
            np.testing.assert_allclose(e.mean(), row["all"]["mse"] * 1e6, atol=1e-10, rtol=0)
            for i, group in enumerate(("old", "missing", "pose", "pose_missing")):
                np.testing.assert_allclose(e[i::4].mean(), row["groups"][group]["mse"] * 1e6,
                                           atol=1e-10, rtol=0)
            errors.setdefault(key.rsplit("_", 1)[0] if key[-1].isdigit() else key, []).append(e)
        avg = {key: np.mean(value, axis=0) for key, value in errors.items()}
        pairs = [("joint", "mlp_solve"), ("mlp_solve", "robust")]
        if name == "factors":
            pairs += [("signed", k) for k in ("joint", "mlp_solve", "shuffled")]
        rng = np.random.default_rng(2408)
        indices = 4 * rng.integers(64, size=(5000, 64, 4), dtype=np.int32) + np.arange(4)
        checks = {}
        for a, b in pairs:
            delta = avg[a] - avg[b]
            draws = delta[indices].mean(axis=(1, 2))
            checks[a + "_minus_" + b] = dict(mean=float(delta.mean()),
                median=float(np.median(delta)), a_better=int((delta < 0).sum()),
                a_worse=int((delta > 0).sum()), bootstrap95=np.quantile(draws, [.025, .975]).tolist())
        summaries[name] = checks
    return summaries


def replay(r, scene, name, record):
    model = Policy(name, ROOT / "results/b3/models", scene)
    state = State.empty()
    snapshots = []
    for frame, check in zip(r.frames, record["committed"], strict=True):
        state = model.update(state, frame)
        if (state.fingerprint != check["after"] or model.last_ids.tolist() != check["kept"]
                or (model.last_base, model.last_pool, model.used_model) !=
                (check["base"], check["pool"], check["used_model"])):
            raise ValueError(f"Commit drift in {scene}, {name}, {frame.uid}")
        snapshots.append(state)
    if state.fingerprint != record["final"]:
        raise ValueError("Final state mismatch")
    return snapshots


def score(query, images, cm):
    z = query.depth.astype(float)
    valid = np.isfinite(z) & (z > 0)
    edge = _edges(z, valid, .10)[valid]
    obj = query.mask[valid] if query.mask is not None else None
    stats, outcomes = {}, {}
    for when, branch in images.items():
        states = {k: _states(v[valid].astype(float), z[valid], cm / 100) for k, v in branch.items()}
        stats[when], outcomes[when] = {}, {}
        for method, state in states.items():
            baseline = states["b1"]
            delta = (state == CORRECT).astype(int) - (baseline == CORRECT)
            outcomes[when][method] = delta
            stats[when][method] = dict(
                states=np.bincount(state, minlength=4).tolist(),
                gain=int((delta > 0).sum()), harm=int((delta < 0).sum()),
                net=int(delta.sum()), edge_net=int(delta[edge].sum()),
                object_net=int(delta[obj].sum()) if obj is not None else None)
    # Count the same ray in the same camera at both checkpoints. Exclude last queries
    # without subsequent updates from these persistence counts.
    if "plus3" in images:
        stats["persistence"] = {}
        for method, delta in outcomes["prefix"].items():
            final = outcomes["final"][method]
            stats["persistence"][method] = dict(
                prefix_gains=int((delta == 1).sum()), gains_retained=int(((delta == 1) & (final == 1)).sum()),
                prefix_harms=int((delta == -1).sum()), harms_retained=int(((delta == -1) & (final == -1)).sum()))
    return stats


def fork_once(r, scene, published, i, n, b1):
    """Change just the final write before q_i. Subsequent policies are both B1."""
    old, action = r.read(n - 1)
    frame = r.frames[n - 1]
    if old.fingerprint != b1[n - 2].fingerprint:
        raise ValueError("Pre-fork state mismatch")
    prediction = r.mapper(old.points, frame.K, frame.pose, frame.size)[0]
    policies = {m: Policy(m, ROOT / "results/b3/models", scene)
                for m in ("b1", "top36_fill", "b3_risk")}
    branches, chosen = {}, {}
    for m, policy in policies.items():
        ids, points = policy.select_points(frame, action, prediction)
        frozen = next(f for f in published[m]["frozen"] if f["event"] == n - 1)
        if ids.tolist() != frozen["kept"]:
            raise ValueError("Frozen proposal mismatch")
        chosen[m] = ids
        branches[m] = apply_action(old, dict(action, extra=points), frame, r.cfg, r.mapper)
    if branches["b1"].fingerprint != b1[n - 1].fingerprint:
        raise ValueError("Factual first write not reproduced")
    if (len(chosen["top36_fill"]) != len(chosen["b3_risk"]) or
            not np.array_equal(chosen["top36_fill"][36:], chosen["b3_risk"][36:])):
        raise ValueError("Unmatched refill")

    def compare(current, q):
        depth = {m: r.mapper(s.points, q.K, q.pose, q.size)[0][..., 4] for m, s in current.items()}
        return {str(cm): score(q, {"fork": depth}, cm)["fork"] for cm in (10, 5)}

    query = r.queries[i]
    data = dict(original=len(action["extra"]), selected=len(chosen["b3_risk"]),
                prefix=compare(branches, query))
    if n == len(r.frames):
        return data
    fixed = branches.copy()
    for j in range(n, len(r.frames)):
        follow = r.frames[j]
        branches = {m: policies["b1"].update(s, follow) for m, s in branches.items()}
        if branches["b1"].fingerprint != b1[j].fingerprint:
            raise ValueError("Factual continuation drift")
        if j < n + 3:
            _, plan = r.read(j)
            fixed = {m: apply_action(s, plan, follow, r.cfg, r.mapper) for m, s in fixed.items()}
            if fixed["b1"].fingerprint != b1[j].fingerprint:
                raise ValueError("Fixed plan drift")
        if j == n + 2:
            data["plus3_fixed"] = compare(fixed, query)
            data["plus3"] = compare(branches, query)
            data["next_query"] = compare(branches, r.queries[i + 1])
    data["final"] = compare(branches, query)
    return data


def audit_scene(path, scene, published):
    r = Replay(path / "sequence.json", path / "tx02", "cpu")
    report = (ROOT / f"results/real_v1/{scene}_report.json.gz"
              if scene in ("bonn", "vista") else path / "report02.json")
    if load(report)["query_hashes"] != {q.uid: q.fingerprint for q in r.queries}:
        raise ValueError("Query drift")
    maps = {m: replay(r, scene, m, published[m]) for m in METHODS}
    results = []
    for i, q in enumerate(r.queries):
        n = sum(f.time < q.time for f in r.frames)
        if n != (i + 1) * 3 or len(r.frames) != 3 * len(r.queries):
            raise ValueError("Unexpected map/query interleaving")
        stops = dict(prefix=n, final=len(r.frames))
        if n + 3 <= len(r.frames):
            stops["plus3"] = n + 3
        images = {when: {m: r.mapper(path_[j-1].points, q.K, q.pose, q.size)[0][..., 4]
                         for m, path_ in maps.items()} for when, j in stops.items()}
        row = dict(query=q.uid, seconds=round(q.time - r.frames[0].time, 6),
                   previous_frame=r.frames[n-1].uid, map_frames=n)
        for cm in (10, 5):
            for m in METHODS:
                paired = transitions(images["final"]["b1"], images["final"][m], q.depth, cm / 100)
                np.testing.assert_array_equal(paired, published[m]["per_view"][str(cm)][i])
                if n == len(r.frames):
                    np.testing.assert_array_equal(images["prefix"][m], images["final"][m])
            row[str(cm)] = score(q, images, cm)
        row["fork_once"] = fork_once(r, scene, published, i, n, maps["b1"])
        results.append(row)
    return dict(sequence_sha256=r.seq.sha, n_updates=len(r.frames), queries=results)


def run(work):
    published = load(ROOT / "results/b3/quality.json")
    clips = {}
    for scene, subdir in CLIPS.items():
        clips[scene] = audit_scene(work / subdir, scene, published[scene])
        print(scene, "checked", len(clips[scene]["queries"]), "views", flush=True)
    return dict(scope="Exploratory replay on previously examined, posed RGB-D clips. CPU. No training.",
                checkpoints="prefix strictly before query, plus3 after three later writes, final at end",
                state_order=["near", "correct", "far", "miss"], comparison="against B1 at same checkpoint",
                synthetic_units="MSE * 1e6, averaged over initializations before paired profile bootstrap",
                synthetic=section_checks(), clips=clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    data = run(args.work)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
