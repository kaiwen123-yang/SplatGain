"""Compare interventions on one immutable set of sources; scoring is a distinct job."""
from statistics import mean
import sys
import time

import cv2
import torch

from experiments.v3ae_scene import analytical, close, construct, load
from experiments.v3ah_examples import ROOT, OUT, DEV, read, publish, digest, example, tensor_id
from experiments.v3ah_fit import SEEDS, KIND, restore, version
from experiments.v3ag_maps import score
from splatgain.v3ah_choices import Board, choose

FIELDS = ROOT/"maps"
ANALYTIC = ("base", "sequential", "joint5", "finite_seq", "finite_joint")
SWITCHES = ("blank", "shift", "fixed", "linear", "outside", "soft")
ARMS = ANALYTIC + tuple(f"{key}_{seed}" for seed in SEEDS for key in (*KIND, *SWITCHES))


def assignments(network, b, features, name):
    hard = name != "soft"
    how = name if name in SWITCHES and hard else "none"
    with torch.autocast("cuda", torch.bfloat16):
        x, u, aux = network(b, features, hard=hard, temperature=.4, intervention=how)
    return x, u, float(aux["response"].abs().mean())


def rows_for_scene():
    yield from [(a, 0, a) for a in ANALYTIC]
    for seed in SEEDS:
        for key in (*KIND, *SWITCHES):
            yield key, seed, f"{key}_{seed}"


@torch.no_grad()
def build(s):
    if s not in DEV:
        raise ValueError("development sets only")
    data, meta = load("smooth", s)
    d = FIELDS/s
    d.mkdir(exist_ok=True, parents=True)
    torch.cuda.synchronize()
    start = time.monotonic()
    scene = construct(data)
    packed = example(data, source=scene)
    b, features = Board(**packed["board"]), packed["features"]
    feature_id = tensor_id(features)
    assert len(scene.owner) == len(scene.field)
    assert int((scene.owner % 2 == 0).sum()) == scene.count
    assert torch.equal(b.available.flatten(), torch.bincount(
        scene.owner, minlength=b.available.numel()) > 0)
    assert int(b.available[:, 1].sum()) == len(scene.field)-scene.count
    torch.cuda.synchronize()
    setup = time.monotonic()-start
    records, matched = [], []
    ref = {}
    primary = {}
    for key, k, name in rows_for_scene():
        response = 0.
        checkpoint = ""
        if k:
            kind = key if key in KIND else "joint"
            if kind == "joint" and k in primary:
                net, checkpoint = primary[k]
            else:
                net, checkpoint = restore(kind, k)
                if kind == "joint":
                    primary[k] = (net, checkpoint)
        torch.cuda.synchronize()
        began = time.monotonic()
        if key in ("base", "sequential", "joint5"):
            x, a, _ = analytical(scene, "joint" if key == "joint5" else key)
            u = a.view(-1, 2)
        elif key.startswith("finite_"):
            x, u = choose(b, mode="joint" if key == "finite_joint" else "sequential")
        else:
            x, u, response = assignments(net, b, features, key)
        torch.cuda.synchronize()
        inference = time.monotonic()-began
        assert torch.isfinite(x).all() and torch.isfinite(u).all() and torch.count_nonzero(x[:6]) == 0
        if key == "joint":
            ref[k] = (x.clone(), u.clone())
        target = d/name
        sealed = close(scene, x, u.flatten(), target, meta, name, steps=1)
        if k:
            v, w = ref[k]
            alive = b.available
            moved = ((u != w) & alive).any(-1)
            new_diff = ((u[:, 1] != w[:, 1]) & alive[:, 1]).sum()
            old_diff = ((u[:, 0] != w[:, 0]) & alive[:, 0]).sum()
            delta = float((x-v).abs().sum())
            matched.append(dict(scene=s, seed=k, method=key, arm=name,
                                tiles=int(alive.any(1).sum()), changed=int(moved.sum()),
                                old_diff=int(old_diff), birth_diff=int(new_diff), pose_l1=delta,
                                resp_abs=response, admission=int(((u[:, 1] > -.25) & alive[:, 1]).sum()),
                                old_changed=int(((u[:, 0] > 0.) & alive[:, 0]).sum())))
        records.append(dict(**sealed, method=key, seed=k, training=version(), features=feature_id,
                            checkpoint=checkpoint, inference_s=inference, prepare_s=setup,
                            peak_bytes=torch.cuda.max_memory_allocated()))
        if k:
            del net
    assert tuple(r["arm"] for r in records) == ARMS
    for name in ("track", "sensor", "features", "base_sha", "slots_sha", "points", "bytes", "writes"):
        assert len({r[name] for r in records}) == 1
    publish(d, "matched", matched)
    publish(d, "sealed", records)


def panel():
    records, changes = [], []
    for s in DEV:
        d = FIELDS/s
        rows = read(d/"sealed.csv")
        assert tuple(r["arm"] for r in rows) == ARMS
        for r in rows:
            assert r["map_id"] == digest(d/r["arm"]/"field.sg16")
            assert r["poses"] == digest(d/r["arm"]/"applied.npy")
            assert r["training"] == version()
        records.extend(rows)
        changes.extend(read(d/"matched.csv"))
    assert len(records) == len(ARMS)*4 and len(changes) == (len(ARMS)-len(ANALYTIC))*4
    assert sum(int(r["writes"]) for r in records) == len(ARMS)*399
    publish(OUT, "maps", records)
    publish(OUT, "decisions", changes)


def signed(q, key):
    return -float(q[key]) if key in ("mae_cm", "miss_pct", "close_pct", "r3_side_false_pct", "lpips") else float(q[key])


KEYS = ("ok10_pct", "ok2_pct", "edge10_pct", "miss_pct", "mae_cm", "close_pct", "r3_ok10_pct",
        "r3_side_false_pct", "r3_three_shape_pct", "r7_three_shape_pct", "psnr", "ssim", "lpips")


def collect():
    panel()
    scores, summaries, paired = [], [], []
    for s in DEV:
        d = FIELDS/s
        rows = read(d/"scores.csv")
        assert tuple(r["arm"] for r in rows) == ARMS
        for r, receipt in zip(rows, read(d/"sealed.csv"), strict=True):
            assert r["key"] == receipt["map_id"] and r["table"] == digest(d/r["arm"]/"views.csv")
            assert int(r["net"]) == int(r["gained"])-int(r["harmed"])
            scores.append(dict(**r, method=receipt["method"], seed=int(receipt["seed"]),
                               admission=int(receipt["nonzero_new"]), active=int(receipt["active_old"]),
                               shift_mm=float(receipt["translation_mm"])))
    methods = (*ANALYTIC, *KIND, *SWITCHES)
    by = {}
    for key in methods:
        rows = [r for r in scores if r["method"] == key]
        assert len(rows) == (4 if key in ANALYTIC else 12)
        assert sum(int(r["views"]) for r in rows) == 81*len(rows)//4
        for r in rows:
            by[key, r["scene"], r["seed"]] = r
        summaries.append(dict(arm=key, fields=len(rows), **{k: mean(float(r[k]) for r in rows)
                          for k in (*KEYS, "admission", "active", "shift_mm")}))
    for key in methods:
        if key == "joint":
            continue
        diffs = {}
        for s in DEV:
            for k in SEEDS:
                left, right = by["joint", s, k], by[key, s, 0 if key in ANALYTIC else k]
                diffs[s, k] = {v: signed(left, v)-signed(right, v) for v in KEYS}
        scene = {s: mean(diffs[s, k]["ok10_pct"] for k in SEEDS) for s in DEV}
        seeds = {f"seed{k}": mean(diffs[s, k]["ok10_pct"] for s in DEV) for k in SEEDS}
        delta = {v: mean(q[v] for q in diffs.values()) for v in KEYS}
        leave = [mean(v for t, v in scene.items() if t != s) for s in DEV]
        passed = (delta["ok10_pct"] > 0 and delta["edge10_pct"] >= 0 and delta["miss_pct"] >= 0
                  and sum(v > 0 for v in scene.values()) >= 3 and min(seeds.values()) > 0)
        paired.append(dict(control=key, **delta, wins=sum(q["ok10_pct"] > 0 for q in diffs.values()),
                           min_leave=min(leave), max_leave=max(leave), **scene, **seeds, passes=int(passed)))
    publish(OUT, "scores", scores)
    publish(OUT, "summary", summaries)
    publish(OUT, "pairs", paired)
    print("checked", len(scores), len(paired), sum(int(r["views"]) for r in scores), flush=True)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1] in ("panel", "collect"):
        {"panel": panel, "collect": collect}[sys.argv[1]]()
    elif sys.argv[1] == "score":
        score(sys.argv[2], FIELDS)
    else:
        assert sys.argv[1] == "build"
        torch.cuda.set_per_process_memory_fraction(.14)
        build(sys.argv[2])
