"""Causal per-ID edits of frozen two-batch proposals, with post-seal sensor/scan scoring."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s7_sensor import (SEEDS, KEYS, S6, Frame, digest, counts, unpack, delta,
                                   unassisted_inputs, branch, split, bonn_pairs)
from experiments.s7_views import measures
from splatgain.layer_guard import (DIAGNOSTICS, DERIVATIVES, LOCAL, RULES, color_derivative,
                                   evidence, tile_vetoes, vetoes)
from splatgain.birth import regions, assignment, apply
from splatgain.footprint import radius
from splatgain.real import bonn
from splatgain.real.sequence import Sequence
from splatgain.tiled import Tiled

ROOMS = ("bonn", "vista", "vista_new", "vista_b3")
ARMS = ("original", *RULES)


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bonn_commands(work, items):
    """Repeat the exact S7 packet stream and verify the recorded action strings."""
    from experiments.s6_decisions import load
    from splatgain.multiview import Probe
    from splatgain.online import StreamPolicy
    docs = read(ROOT / "results/s7/sensor_live_identity.csv")
    expected = {int(r["seed"]): r for r in docs if r["method"] == "attention"}
    fp = digest(*(digest(f.K, f.rgb, f.depth).encode() for f in items))
    if any(v["packets"] != fp for v in expected.values()):
        raise ValueError("unmatched S7 sensor input")
    folders = SimpleNamespace(local=work/"s5/local01", upper=work/"s5/gate01",
                              gate=work/"s6/gate01", value=work/"s6/value01",
                              experts=work/"s6/experts01")
    probe = Probe(work / "s8/guard/native")
    events = {}
    for seed in SEEDS:
        restored = load(folders, "bonn", seed)
        params = {k: restored[k] for k in ("base", "gates", "experts", "cost")}
        params["values"] = {}
        agent = StreamPolicy(params, probe, seed, ("fixed", "attention", "normal"), "middle2")
        fields, _, records = branch(items, agent)
        if digest(np.array([e["actions"] for e in records], dtype="S48")) != expected[seed]["actions"]:
            raise ValueError("S7 command drift")
        for field, event in zip(fields, records, strict=True):
            event["verified"] = digest(*(field[k] for k in KEYS))
        events[seed] = records
    return events


def stage(base, previous, active, group, code, r, low, j):
    """Persist shape edits and expire only active middle-radius expansions."""
    from splatgain.duration import advance, remember
    state = dict(base)
    if previous is not None:
        n = len(previous["ids"])
        for k in ("log_scale", "opacity_logit", "orientation"):
            state[k] = np.concatenate((previous[k], base[k][n:]))
    state, active, retired, _ = advance(active, j, state, base["counts"], low, "middle2")
    new = remember(j, state, group, base["counts"], code, r)
    if new:
        active.append(new)
    return apply(state, code, low.pose[:3, :3]), active, retired


def seal(room, items, logs, group_names, backend, capture=None):
    """Shared tracker/centers are independent of edited shapes. Each arm has its own state."""
    import cv2
    from splatgain.stream import RGBDStream
    cv2.setRNGSeed(2407)
    system = RGBDStream(stride=4, max_additions=3072)
    paths = {("keep", 0): []}
    derivatives = group_names == DERIVATIVES
    methods = ("original", *group_names)
    paths.update({(method, seed): [] for seed in SEEDS for method in methods})
    memory = {k: [] for k in paths}
    rows, window = [], []
    start = 0
    for i, f in enumerate(items):
        track = system.push(f)
        if not track["committed"]:
            raise ValueError("tracking failure")
        T = np.asarray(track["pose"])
        window.append(Frame(f.uid, f.time, f.K, T, f.rgb, f.depth))
        if i % 3 != 2:
            continue
        j = i // 3
        base = system.mapper._state()
        K = f.K.copy()
        K[:2, 2] -= 1
        K[:2] /= 4
        low = Frame(f.uid, f.time, K, T, f.rgb[1::4, 1::4], f.depth[1::4, 1::4])
        group = regions(base, start, low)
        r = radius(base, group)
        paths["keep", 0].append({k: base[k] for k in KEYS})
        signature = digest(group)
        codes = {}
        for seed in SEEDS:
            event = logs[seed][j]
            if event["cohort"] != signature:
                raise ValueError("different frozen candidates")
            codes[seed] = assignment(group, np.array(list(map(int, event["actions"]))))
        pool = np.flatnonzero(np.any([v == 6 for v in codes.values()], axis=0))
        features = evidence(base, pool, window, f.time)
        if derivatives:
            grads = [color_derivative(base, view, backend)[pool] for view in window]
            features.update(grad_now=grads[-1], grad_all=np.mean(grads, axis=0))
        for seed, code in codes.items():
            event = logs[seed][j]
            proposal = np.flatnonzero(code == 6)
            in_pool = code[pool] == 6
            scores = {k: v[in_pool] for k, v in features.items()}
            if group_names == LOCAL:
                blocked = tile_vetoes(code, group, scores, seed, j)
            else:
                blocked = vetoes(code, scores, seed, j, group=group_names)
            joint = blocked["joint"] if "joint" in blocked else vetoes(code, scores, seed, j)["joint"]
            if capture is not None:
                capture(j, seed, code, group, scores)
            blocked["original"] = np.empty(0, dtype=np.int64)
            for method in methods:
                key = method, seed
                series = paths[key]
                veto = blocked[method]
                issued = code.copy()
                issued[veto] = 0
                previous = series[-1] if series else None
                state, memory[key], retired = stage(base, previous, memory[key], group,
                                                     issued, r, low, j)
                if method == "original":
                    if retired != event["retired"]:
                        raise ValueError("wrong expiry")
                    if room == "bonn":
                        if digest(*(state[k] for k in KEYS)) != event["verified"]:
                            raise ValueError("S7 unassisted map mismatch")
                    elif digest(*state.values()) != event["state"]:
                        raise ValueError("S6 map mismatch")
                else:
                    # Neither expiry nor a veto can affect orientation or opacity.
                    original = paths["original", seed][-1]
                    for k in ("orientation", "opacity_logit"):
                        if not np.array_equal(original[k], state[k]):
                            raise ValueError("non-scale change")
                        state[k] = original[k]
                series.append({k: state[k] for k in KEYS})
                ids = np.searchsorted(proposal, veto)
                rows.append(dict(room=room, seed=seed, batch=j, last=f.uid, method=method,
                                 born=len(group)-start, eligible=int((group >= 0).sum()),
                                 wide=len(proposal), veto=len(veto), retired=retired,
                                 overlap_joint=len(np.intersect1d(veto, joint)),
                                 **{k: round(float(scores[k][ids].sum()), 7)
                                    for k in ("far", "near", "same", "missing", "joint")},
                                 **{k: round(float(scores[k][ids].sum()), 7)
                                    for k in DERIVATIVES if derivatives},
                                 candidates=digest(proposal), selected=digest(veto),
                                 source=digest(code), executed=digest(issued)))
        start = len(group)
        window.clear()
    if window or any(len(paths["keep", 0]) != len(v) for v in logs.values()):
        raise ValueError("unmatched sequence length")
    return paths, rows


def score(room, seq, paths, origin, factor, backend):
    from experiments.s3_trace import sensor
    raw = dict(sensor(room, seq))
    if room == "bonn":
        rays = bonn._depth_rays()
        noalign = {uid: bonn.align_depth(img, rays, np.eye(4), np.eye(4))
                   for uid, _, img in bonn_pairs(seq, seq.queries)}
    rows = []
    for i, q in enumerate(seq.scoring()):
        if sum(m["timestamp"] < q.time for m in seq.maps) != 3 * i + 3:
            raise ValueError("prefix timing drift")
        pose = np.linalg.inv(origin) @ q.pose
        pose[:3, 3] *= factor
        obs = raw[q.uid]
        common, zones = split(q.depth, obs)
        other = noalign[q.uid] if room == "bonn" else obs
        same = common & (other >= .12) & (other <= 8)
        early = {}
        for clock, j in (("arrival", i), ("final", -1)):
            for key, series in paths.items():
                method, seed = key
                field = series[j]
                img = backend(field, q.K, pose, q.size)[0]
                z = np.where(img[..., 5] > 0, img[..., 5], np.inf)
                m, good = measures(z, img[..., :3], q)
                if method == "keep":
                    before, base = z, good
                a = good - base
                b = delta(before, z, obs)
                values = unpack(counts(a, b, common))
                if clock == "arrival":
                    early[key] = a
                extra = dict(persist_gain="", persist_harm="", gain_to_harm="", harm_to_gain="")
                if clock == "final":
                    prev = early[key]
                    extra.update(persist_gain=((prev > 0) & (a > 0)).sum(),
                                 persist_harm=((prev < 0) & (a < 0)).sum(),
                                 gain_to_harm=((prev > 0) & (a < 0)).sum(),
                                 harm_to_gain=((prev < 0) & (a > 0)).sum())
                rows.append(dict(room=room, query=q.uid, clock=clock, method=method, seed=seed,
                    points=len(field["ids"]), repair=(a > 0).sum(), harm=(a < 0).sum(),
                    **m, **values, **extra, ref_missing=a[(q.depth > 0) & ~common].sum(),
                    far_flip=((a > 0) & (b < 0) & zones["edge_far10"]).sum(),
                    edge_agree_ref=a[zones["edge_le5"]].sum(),
                    edge_agree_sensor=b[zones["edge_le5"]].sum(),
                    common_both=same.sum(), ref_both=a[same].sum(), sensor_both=b[same].sum(),
                    noalign_both=delta(before, z, other)[same].sum()))
        print(room, q.uid, "scored", flush=True)
    return rows


def verify(room, rows, doc):
    """Confirm the reference arms before writing any results."""
    if room == "bonn":
        stored = read(ROOT / "results/s7/sensor_live_identity.csv")
    for clock in ("arrival", "final"):
        for seed in (0, *SEEDS):
            method = "original" if seed else "keep"
            path = [e for e in rows if e["seed"] == seed and e["clock"] == clock
                    and e["method"] == method]
            if room == "bonn":
                status = "attention" if seed else "keep"
                rec, = (x for x in stored if x["method"] == status and int(x["seed"]) == seed
                        and x["clock"] == clock)
                for old, now in (("correct10", "all_ok10"), ("correct5", "all_ok5"),
                                 ("ref_common", "ref"), ("sensor_common", "sensor")):
                    if int(rec[old]) != sum(r[now] for r in path):
                        raise ValueError("S7 sensor score drift")
            else:
                tag = f"fixed_middle2_{seed}" if seed else "keep"
                rec = doc["arms"][tag][clock]
                if [[r[k] for k in ("query", "all_ok10", "all_ok5", "points")]
                        for r in path] != rec["per_view"]:
                    raise ValueError("S6 query mismatch")
            db = -10*np.log10(sum(r["sse"] for r in path)/sum(r["channels"] for r in path))
            if abs(db - float(rec["psnr_db"])) > 1.e-6:
                raise ValueError("color mismatch")


def run(room, work, output, tag=""):
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if room == "bonn":
        items = unassisted_inputs(work, "identity")
        logs = bonn_commands(work, items)
        doc = None
    else:
        from experiments.s4_deadline import frames
        seq, items, origin, factor = frames(room, work)
        doc = json.loads((S6 / "cap" / f"{room}.json").read_bytes())
        if doc["manifest"] != seq.sha:
            raise ValueError("S6 manifest mismatch")
        logs = {s: doc["arms"][f"fixed_middle2_{s}"]["events"] for s in SEEDS}
    backend = Tiled("cpu", build_dir=work / "s8/guard/native")
    group = {"": RULES, "grad_": DERIVATIVES, "diag_": DIAGNOSTICS, "tile_": LOCAL}[tag]
    paths, events = seal(room, items, logs, group, backend)
    print(room, "sealed", len(events), flush=True)
    if room == "bonn":
        seq = Sequence(work / "real/bonn/sequence.json", 1)
        expected = json.loads((S6 / "cap/bonn.json").read_bytes())["manifest"]
        if seq.sha != expected:
            raise ValueError("Bonn manifest mismatch")
        origin, factor = np.asarray(seq.maps[0]["T_wc"]), 1.
    rows = score(room, seq, paths, origin, factor, backend)
    verify(room, rows, doc)
    save(output / f"guard_{tag}actions_{room}.csv", events)
    save(output / f"guard_{tag}views_{room}.csv", rows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--output", type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--derivatives", dest="tag", action="store_const", const="grad_", default="")
    group.add_argument("--diagnostics", dest="tag", action="store_const", const="diag_")
    group.add_argument("--tiles", dest="tag", action="store_const", const="tile_")
    p.add_argument("room", choices=ROOMS)
    args = p.parse_args()
    run(args.room, args.work, args.output, args.tag)
