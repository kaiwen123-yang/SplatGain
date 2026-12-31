"""Decode the actual files on unused cameras. All outputs are scene or fold aggregates."""
from collections import Counter
from pathlib import Path
import os
import sys
import json

import torch
from experiments.v4_queue import ROOT, sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v5_score import probes, geometry, result, ssim
from experiments.v5_packets import inputs
from experiments.v8_grade import raw, join
from experiments.v8_store import init, gpu, parts, reopen, V7, original
from experiments.v8_write import HOME, ARMS
from experiments.v8_data import STORE, verify, DEV, LAPS
from splatgain.v5_wire import decode


def dot(cloud, context, mode):
    K, V, c, _, _, _, _, lost = context
    from splatgain.v7_observe import render
    if not torch.equal(K[:1].expand_as(K), K):
        raise RuntimeError("camera intrinsics changed within a batch")
    def draw(g):
        if c.shape[1:3] == (480, 640):
            return raw(g, V, K[0], lost)
        pic, alpha, _ = render(g, V, K[0], *c.shape[1:3])
        pic[lost] = 0.
        alpha[lost] = 0.
        a = alpha[..., 0]
        return torch.where(a >= .5, pic[..., 3], 0.).double(), pic[..., :3], a
    if len(cloud) == 3:
        from splatgain.v8_profiles import resolve
        z, color = resolve(*(draw(g) for g in cloud), mode)
    elif len(cloud) == 6:
        import gsplat
        pic, alpha, _ = gsplat.rasterization(*cloud[:5], V, K, c.shape[2], c.shape[1],
                                              sh_degree=cloud[5], packed=False, eps2d=.09,
                                              near_plane=.05, render_mode="RGB+ED",
                                              backgrounds=V.new_full((len(V), 3), .05))
        pic[lost] = 0.
        z = torch.where(alpha[..., 0] >= .5, pic[..., 3], 0.).double()
        color = pic[..., :3]
    elif len(cloud) == 1:
        z, color, _ = draw(cloud[0])
    else:
        z, color = join(*(draw(g) for g in cloud), mode)
    return z, (255*color).clamp(0, 255).byte()


def statistics(ctx, z, pic, cnn, baseline):
    _, _, c, d, valid, edge, lines, _ = ctx
    hit = (z > 0) & valid
    diff = z - d
    good = hit & (diff.abs() <= .1)
    near = hit & (diff < -.1)
    if baseline is None:
        baseline = good, near
    ref, front = baseline
    a = pic.permute(0, 3, 1, 2).contiguous().float()
    t = c.permute(0, 3, 1, 2).contiguous().float()
    stats = dict(valid=valid.sum(), edge=edge.sum(), hits=hit.sum(),
                 ok2=(hit & (diff.abs() <= .02)).sum(), ok10=good.sum(), close=near.sum(),
                 miss=(valid & ~hit).sum(), distant=(hit & (diff > .1)).sum(), edge10=(good & edge).sum(),
                 abs_m=diff.abs()[hit].sum(), sse=(a-t).square().sum(dtype=torch.float64),
                 ssim=ssim(t/255., a/255.).sum(), lpips=cnn(t/127.5-1., a/127.5-1.).double().sum(),
                 gained=(good & ~ref).sum(), harmed=(ref & ~good).sum(), repaired=(good & front).sum(),
                 new_front=(near & ~front).sum())
    for kind in ("r3", "r7", "obj3", "obj7"):
        if kind not in lines:
            stats[kind + "_n"] = stats[kind + "_hit"] = good.new_zeros((), dtype=torch.long)
            continue
        ix, inv, n, truth = lines[kind]
        depth = z.flatten()[ix]
        match = ((depth >= .30) & (depth <= 8.) & ((depth-truth).abs() <= .10)).all(1)
        peak = match & ((depth[:, [0, 2]] - depth[:, 1:2]) > .1000001).all(1)
        included = peak.new_zeros(n, dtype=torch.int32)
        included.scatter_reduce_(0, inv, peak.int(), "amax")
        stats[kind + "_n"] = match.new_tensor(n, dtype=torch.long)
        stats[kind + "_hit"] = included.sum()
    return stats, baseline, good


def corridor_controls(s):
    n = s[-1]
    yield "map", (gpu(decode(original(n))),), "standard"
    for base, path in (("marginal768", ROOT / "fit_surface/marginal" / n / "step768.bin"),
                       ("small2304", ROOT / "horizon/small_pose" / n / "n2304.bin"),
                       ("local2304", ROOT / "horizon/local_pose" / n / "n2304.bin")):
        rec, = [q for q in json.loads((path.parent / "sealed.json").read_text()) if q["arm"] == path.stem]
        assert rec["field"] == sha(path)
        yield base, tuple(gpu(g) for g in parts(path.read_bytes())), "mix_rgb"


def maps(s, include=True):
    verify(s)
    yield "compact", (gpu(inputs(V7/"inputs"/s)[-1]),), "standard"
    if s in LAPS:
        yield from corridor_controls(s)
    base = tuple(gpu(g) for g in parts((STORE/s/"input.bin").read_bytes()))
    yield "standard", base, "standard"
    yield "separate", base, "mix_rgb"
    if include:
        for a, payload in reopen(HOME/s, ARMS):
            yield a, tuple(gpu(g) for g in parts(payload)), "mix_rgb"


def score(s, fields, limit=None, batch_size=4):
    from experiments.v3o_controls import metric
    import itertools
    cnn = metric()
    totals = {key:Counter() for key, _, _ in fields}
    queries = iter(probes(s))
    views = size = lost = 0
    while True:
        batch = list(itertools.islice(queries, batch_size))
        if not batch:
            break
        ctx = geometry(batch)
        base = original_hit = separate = None
        for key, cloud, mode in fields:
            z, pic = dot(cloud, ctx, mode)
            stats, base, good = statistics(ctx, z, pic, cnn, base)
            if key == "compact":
                original_hit = good
            if key == "separate":
                separate = good
            if separate is not None:
                stats["vs_fix"] = (good & ~separate).sum()
                stats["vs_break"] = (separate & ~good).sum()
            else:
                stats["vs_fix"] = stats["vs_break"] = good.new_zeros((), dtype=torch.long)
            totals[key].update(stats)
        assert original_hit is not None and separate is not None
        views += len(batch)
        size += ctx[2].numel()
        lost += int(ctx[-1].sum())
        if limit is not None and views >= limit:
            break
    rows = [result(s, key, counts, views, size, lost) for key, counts in totals.items()]
    control = next(r for r in rows if r["arm"] == "separate")
    for row in rows:
        assert row["ok10"] - rows[0]["ok10"] == row["net"]
        if row["arm"] in ARMS:
            assert row["ok10"] - control["ok10"] == row["vs_fix"] - row["vs_break"]
    return rows


def validate(s, rows):
    prior = Path(os.environ["SG_V6"]) / "pair/direct/results" / f"panel_{s}.csv"
    anchor = read(prior)[0]
    for k in ("scene", "views", "lost", "valid", "edge", "ok2", "ok10", "sse", "miss", "close", "distant",
              "r3_n", "r3_hit", "r7_n", "r7_hit", "obj3_n", "obj3_hit", "obj7_n", "obj7_hit"):
        assert str(rows[0][k]) == anchor[k], (s, k, rows[0][k], anchor[k])
    if s in LAPS:
        for row in rows:
            key = row["arm"]
            if key in ("marginal768", "small2304", "local2304"):
                if key == "marginal768":
                    path, method, action = "fit_quality", "marginal", "step768_mix_rgb"
                else:
                    path, method, action = "horizon_quality", key[:-4] + "_pose", "n2304_mix_rgb"
                item, = [v for v in read(ROOT/"results"/(path+".csv"))
                         if v["camera"] == "x1" and v["fold"] == s[-1] and
                         v["method"] == method and v["arm"] == action]
                for k in ("sse", "ok2", "ok10", "miss", "close", "distant"):
                    assert int(item[k]) == row[k], (key, k, item[k], row[k])


@torch.inference_mode()
def main(s):
    assert s in DEV
    init()
    fields = list(maps(s))
    rows = score(s, fields)
    validate(s, rows)
    save("ray_panel_" + s, rows)


if __name__ == "__main__":
    main(sys.argv[1])
