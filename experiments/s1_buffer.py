"""Fixed one-step controls for uncertain base births. No changes to the B1 pipeline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_attribution import (
    CLIPS, FACTOR, FORCE, SIMPLE, WEIGHTS, Map, Replay, State, effect, ids, load,
    policies, render, scaled, tiled_proposal, transplant)
from splatgain.decision import transitions
from splatgain.real.mapping import optimize
from splatgain.real.metrics import _edges

MODES = ("original", "soft", "wait")
LOW, SUPPORT = .25, .05


@dataclass(frozen=True)
class Pending:
    keys: np.ndarray
    points: np.ndarray


def empty():
    return Map(State.empty(), np.empty(0, np.int64))


def supported(points, f):
    p = (points[:, :3].astype(float) - f.pose[:3, 3]) @ f.pose[:3, :3]
    z = p[:, 2]
    uv = np.rint((p @ f.K.T)[:, :2] / np.where(z[:, None] > 0, z[:, None], 1.)).astype(int)
    u, v = uv.T
    h, w = f.size
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (z > 0)
    obs = f.depth[v.clip(0, h-1), u.clip(0, w-1)]
    return inside & (obs >= .12) & (obs <= 8.) & (np.abs(obs-z) <= SUPPORT)


def resolve(old, pending, f, mode):
    if pending is None or not len(pending.keys):
        return old, 0, 0
    ok = supported(pending.points, f)
    if mode == "wait":
        updated = Map(old.state.add(pending.points[ok]), np.r_[old.keys, pending.keys[ok]])
    elif mode == "soft":
        _, i, j = np.intersect1d(old.keys, pending.keys, return_indices=True)
        if len(i) != len(ok) or not np.array_equal(old.state.points[i, :4], pending.points[j, :4]):
            raise ValueError("Pending ID mismatch")
        keep = np.ones(len(old.keys), bool)
        keep[i[~ok[j]]] = False
        p, v = old.state.points.copy(), old.state.velocity.copy()
        p[i, 7] = pending.points[j, 7]
        v[i, 3] = 0.
        updated = Map(State(p[keep], v[keep]), old.keys[keep])
    else:
        raise ValueError("Unexpected pending points")
    return updated, int(ok.sum()), int((~ok).sum())


def write(old, f, policy, mode, first):
    pool, pred = tiled_proposal(old.state, f, policy.cfg, policy.render)
    selected, extra = policy.select_points(f, pool, pred)
    pixel, base = pool["base_pixels"], pool["base"]
    keys = ids(f.uid, pixel, pool["peak_pixels"][selected])
    alpha = pred[..., 3].ravel()[pixel]
    band = (alpha >= LOW) & (alpha < .5)
    if first:
        band[:] = False
    pending = None
    if mode != "original":
        pending = Pending(keys[:len(base)][band], base[band])
        if mode == "soft":
            base = base.copy()
            base[band, 7] = LOW
        elif mode == "wait":
            keys = np.r_[keys[:len(base)][~band], keys[len(base):]]
            base = base[~band]
        else:
            raise ValueError("Unknown treatment")
    raw = old.state.add(np.concatenate([base, extra]))
    new = Map(optimize(raw, f, policy.cfg, policy.render), np.r_[old.keys, keys])
    if len(new.keys) != len(np.unique(new.keys)):
        raise ValueError("Duplicate physical ID")
    info = dict(frame=f.uid, base=len(pixel), band=int(band.sum()), extra=len(selected),
                points=len(new.keys), model=bool(policy.used_model))
    return new, pending, info


def trajectory(frames, rules, mode, active):
    old, pending, states, log = empty(), None, [], []
    for i, f in enumerate(frames):
        old, accepted, rejected = resolve(old, pending, f, mode)
        old, pending, info = write(old, f, rules[FORCE if active else SIMPLE], mode, i == 0)
        states.append(old)
        log.append(dict(**info, accepted=accepted, rejected=rejected))
    return states, log


def assess(r, queries, paths, when):
    totals, rows = {}, []
    for i, q in enumerate(queries):
        j = 3*i + 2 if when == "prefix" else -1
        views = {m: render(r, q, path[j]) for m, path in paths.items()}
        z = q.depth.astype(float)
        valid = z > 0
        regions = dict(full=valid, edge=_edges(z, valid, .1))
        if q.mask is not None:
            regions["object"] = valid & q.mask
        row = dict(query=q.uid)
        for region, use in regions.items():
            for cm in (10, 5):
                key = region + str(cm)
                row[key] = {}
                for mode, depth in views.items():
                    t = (transitions(views["original"][use], depth[use], z[use], cm/100)
                         if use.any() else np.zeros((4, 4), np.int64))
                    totals.setdefault(key, {}).setdefault(mode, np.zeros_like(t))[:] += t
                    row[key][mode] = int(t[:, 1].sum()-t[1].sum())
        rows.append(row)
    return dict(per_query=rows,
                tables={k: {m: a.tolist() for m, a in v.items()} for k, v in totals.items()})


def targeted(r, frames, queries, rules, prior, mode):
    """Replay the two histories, then change either all gates or the final one only."""
    q = next(q for q in queries if q.uid == prior["query"])
    seq = [f for f in frames if f.time < q.time]
    target = next(j for j, f in enumerate(seq) if f.uid == prior["write"])
    n = len(seq)
    lo, hi = (n-31, n-25) if n == 36 else (n-7, n-4)
    context = prior["context"]
    histories = []
    for past in (0, 1):
        old, pending = empty(), None
        for i, f in enumerate(seq[:target]):
            old = resolve(old, pending, f, mode)[0]
            p = rules[FORCE if past and i >= lo else SIMPLE]
            old, pending, _ = write(old, f, p, mode, i == 0)
        histories.append(resolve(old, pending, seq[target], mode)[0])
    anchor = histories[context]
    if prior["exchange_prior_velocity"]:
        anchor = transplant(anchor, histories[1-context], "v")
    images, details = {}, []
    for edit in (False, True):
        old, pending = anchor, None
        for j in range(target, n):
            f = seq[j]
            old = resolve(old, pending, f, mode)[0]
            active = edit if j == target else (context or j >= hi)
            p = rules[FORCE if active else SIMPLE]
            if j == n - 1:
                for final in (MODES if mode == "original" else [mode]):
                    out, _, info = write(old, f, p, final, False)
                    images.setdefault(final, []).append(render(r, q, out))
                    if final == mode:
                        details.append(info)
            else:
                old, pending, _ = write(old, f, p, mode, False)
    result = {k: effect(q, *z) for k, z in images.items()}
    if mode == "original" and result[mode] != prior["rows"][-1]["cumulative"]:
        raise ValueError("Original fork not reproduced")
    return dict(effects=result, final_write=details)


def clip(args):
    work, name = args
    path = work / CLIPS[name]
    r = Replay(path / "sequence.json", path / "tx02", "cpu")
    source = (ROOT / f"results/real_v1/{name}_report.json.gz" if name in ("vista", "bonn")
              else path / "report02.json")
    if load(source)["query_hashes"] != {q.uid: q.fingerprint for q in r.queries}:
        raise ValueError("Changed query inputs")
    origin = r.frames[0].pose[:3, 3]
    frames = [f if name == "bonn" else scaled(f, origin) for f in r.frames]
    queries = [q if name == "bonn" else scaled(q, origin) for q in r.queries]
    if [sum(f.time < q.time for f in frames) for q in queries] != list(range(3, len(frames)+1, 3)):
        raise ValueError("Changed query timing")
    rules = policies(name)
    result = dict(scale=1. if name == "bonn" else FACTOR, manifest=r.seq.sha, cases=[])
    for m in (SIMPLE, FORCE):
        paths, logs = {}, {}
        for mode in MODES:
            paths[mode], logs[mode] = trajectory(frames, rules, mode, m == FORCE)
        if len({path[0].state.fingerprint for path in paths.values()}) != 1:
            raise ValueError("First write changed")
        expected = (load(ROOT/"results/b3/quality.json")[name][m]["final"] if name == "bonn"
                    else load(ROOT/"results/s1/gate.json")["clips"][name]["final_hash"][m])
        hashes = {k: path[-1].state.fingerprint for k, path in paths.items()}
        if hashes["original"] != expected:
            raise ValueError("Original map drift")
        result[m] = dict(logs=logs, final_hash=hashes,
                         prefix=assess(r, queries, paths, "prefix"), final=assess(r, queries, paths, "final"))
        print(name, m, {mode: sum(q["full10"][mode] for q in result[m]["prefix"]["per_query"])
                        for mode in MODES}, flush=True)
    for c in load(ROOT/"results/s1/attribution_path.json")["cases"]:
        if c["scene"] != name:
            continue
        row = {k: c[k] for k in ("write", "query", "context", "exchange_prior_velocity")}
        for mode in MODES:
            row[mode] = targeted(r, frames, queries, rules, c, mode)
        result["cases"].append(row)
    return result


def run(work, workers):
    files = {k: v for k, v in WEIGHTS.items() if k.endswith("_interaction.json")}
    files["b2/models/vista_interaction.json"] = "24b8a43e341f98d641bd4e23a6be5986845e4aa5790f4bff5fa9b99ddaae00d4"
    for key, expected in files.items():
        if sha256((ROOT/"results"/key).read_bytes()).hexdigest() != expected:
            raise ValueError("Weight mismatch")
    with ProcessPoolExecutor(workers) as pool:
        clips = dict(zip(CLIPS, pool.map(clip, [(work, k) for k in CLIPS]), strict=True))
    return dict(band=[LOW, .5], initial=LOW, depth_tol=SUPPORT,
                scope="Base births only. Prior rule versus low opacity or delayed write, no training.",
                order=["near", "correct", "far", "miss"], clips=clips)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--workers", type=int, choices=range(1,5), default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    data = run(args.work, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
