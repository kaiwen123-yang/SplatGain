"""Same-camera sealed-map readout. Only this stage can access query RGB-D."""
import json
import os
import sys
from unittest.mock import patch

import numpy as np
import torch
from lz4.frame import decompress

from experiments import v7_prior_pose, v7_relocate
from experiments.v4_queue import ROOT
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v7_cr_common import batches, partitions, Counts, TARGET
from experiments.v8_store import V7, FOLDS, gpu, init, original, parts, baseline, reopen
from experiments.v8_build import ACTIONS, folder
from splatgain.v5_wire import decode
from splatgain.v7_observe import render


def cameras(n):
    home = V7 / "prior_frame"
    with patch.object(v7_prior_pose, "HOME", home), patch.multiple(
            v7_relocate, HOME=home, STORE=home / "relocalized"):
        r, aux = v7_prior_pose.load(int(n)), v7_relocate.saved(int(n))["full"]
    return r, aux


def raw(g, inv, k, lost):
    p, a, _ = render(g, inv, k, 480, 640)
    p[lost] = 0.
    a[lost] = 0.
    alpha = a[..., 0]
    return torch.where(alpha >= .5, p[..., 3], 0.).double(), p[..., :3], alpha


def join(old, new, mode="standard"):
    z0, c0, _ = old
    z, c, a = new
    take = z > 0.
    corrected = (c - .05 * (1. - a[..., None])) / a[..., None].clamp_min(.5)
    depth = torch.where(take, z, z0)
    if mode == "standard":
        color = torch.where(take[..., None], corrected, c0)
    elif mode == "old_rgb":
        color = c0
    elif mode == "mix_rgb":
        # Fixed weight. The query image never decides which colour to use.
        color = torch.where(take[..., None], torch.lerp(c0, corrected, .35), c0)
    else:
        raise ValueError(mode)
    return depth, color


def match(rows, old, arm, ref, keys):
    valid = {r["band"]: r for r in rows if r["arm"] == arm}
    saved = {r["band"]: r for r in old if r["arm"] == ref}
    assert set(valid) == set(saved) and valid
    for b in valid:
        for k in keys:
            assert int(valid[b][k]) == int(saved[b][k]), (arm, ref, k, b, valid[b][k], saved[b][k])


@torch.inference_mode()
def evaluate(n, fields, camera="x1", additional=(), batch=4):
    assert str(n) in FOLDS and camera in ("x1", "previous")
    original_field = gpu(decode(original(n)))
    common = [gpu(v) for v in parts(baseline(n))]
    r, aux = cameras(n)
    K = gpu(r["K"])
    K[:2, 2] += .5
    count = Counts(n)
    sums = {}
    frames = 0
    lost_views = 0
    tensors = {name: [gpu(q) for q in parts(data)] for name, data in fields.items()}
    for ix, Q, d, lost in batches(r, size=batch):
        H = Q if camera == "x1" else np.where(r["valid"][ix, None, None], aux[ix], Q)
        inv = gpu(np.linalg.inv(H).astype("f"))
        bands = partitions(d, lost)
        truth = gpu(np.stack([np.frombuffer(decompress((TARGET / str(i)).read_bytes()), np.uint8)
                              .reshape(480, 640, 3) for i in r["order"][ix]]))
        frames += len(ix)
        lost_views += int((~r["valid"][ix]).sum())
        ref, col, _ = raw(original_field, inv, K, lost)
        a, b = (raw(g, inv, K, lost) for g in common)
        paired, pc = join(a, b)
        hit = (paired > 0) & ((paired - d).abs() <= .10) & (d > 0)
        prev_near = (paired > 0) & (paired < d - .10)
        prev_far = (paired > 0) & (paired > d + .10) & (d > 0)

        def collect(key, z, c):
            count.add(key, z, d, ref, bands)
            valid = d > 0
            good = (z > 0) & ((z - d).abs() <= .10) & valid
            near = (z > 0) & (z < d - .10)
            far = (z > 0) & (z > d + .10) & valid
            err = ((255*c).clamp(0, 255).byte().float() - truth).square().sum(dtype=torch.double)
            sums[key] = sums.get(key, 0) + torch.stack([err, (good & ~hit).sum(), (hit & ~good).sum(),
                (near & ~prev_near).sum(), (far & ~prev_far).sum(), (prev_near & good).sum(),
                (prev_far & good).sum(), ((z == 0) & valid & (paired > 0)).sum()])

        collect("map", ref, col)
        collect("separate", paired, pc)
        for key, cloud in tensors.items():
            old, new = (raw(g, inv, K, lost) for g in cloud)
            collect(key, *join(old, new))
            for arm, mode in additional:
                if arm == key:
                    collect(key + "_" + mode, *join(old, new, mode))

    rows = count.rows()
    prev = [v for v in read(V7 / "results/cr_banks.csv") if int(v["fold"]) == int(n)]
    prev_rgb = {v["arm"]: v for v in read(V7 / "results/cr_bank_rgb.csv") if int(v["fold"]) == int(n)}
    prefix = "" if camera == "x1" else "full_"
    for key, arm in (("map", "map"), ("separate", "dense_visible_any")):
        match(rows, prev, key, prefix + arm, ("valid", "ok2", "ok10", "miss", "close", "distant"))
        assert int(sums[key][0]) == int(prev_rgb[prefix + arm]["sse"]), (key, sums[key][0])
    allrows = {r["arm"]: r for r in rows if r["band"] == "all"}
    summary = []
    for key, row in allrows.items():
        extra = dict(zip(("sse", "fixed", "broken", "new_near", "new_far", "corrected_near",
                         "corrected_far", "new_miss"), map(int, sums[key].tolist()), strict=True))
        assert row["ok10"] - allrows["map"]["ok10"] == row["gain"] - row["harm"]
        assert row["ok10"] - allrows["separate"]["ok10"] == extra["fixed"] - extra["broken"]
        summary.append(dict(**row, **extra, views=frames, lost=lost_views, channels=frames*480*640*3))
    for q in [*rows, *summary]:
        q["camera"] = camera
    return rows, summary


def grade(n, phase, camera):
    init()
    rec = json.loads((ROOT / "receipts/reobserve.json").read_text())
    assert not rec["failed"] and len(rec["done"]) == 6
    fields = dict(reopen(folder(n, phase), ACTIONS))
    assert fields.pop("identity") == baseline(n)
    rows, summary = evaluate(n, fields, camera,
                            [(arm, mode) for arm in ("color", "combined") for mode in ("old_rgb", "mix_rgb")])
    for name, items in (("bands", rows), ("quality", summary)):
        save("_".join((name, phase, n, camera)), [dict(phase=phase, **q) for q in items])


if __name__ == "__main__":
    os.umask(0o077)
    grade(*sys.argv[1:])
