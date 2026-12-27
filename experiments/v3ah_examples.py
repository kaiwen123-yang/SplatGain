"""Materialize equal RGB-D input boards before any optimization or scoring.

An example has 12 visible sensor exposures and six separate targets. All of
them are non-query frames from the training sources. A trajectory is supplied
by the previous non-query pose graph, so these are offline experiments.
"""
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import os
import sys

import numpy as np
import cv2
import torch

from experiments.v3ae_scene import construct, load, deliver, read, publish, digest, LIB, TRAIN, DEV
from splatgain.v3ae_factors import SLOTS, BIRTH
from splatgain.v3ah_choices import Board, prepare
from splatgain.v3w_dense import pack, tiles
from splatgain.v3z_edges import separated

RUN = Path(os.environ["SG_RUN"])
ROOT = RUN/"alternatives"
OUT = RUN/"results/v3ah"
IN = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
LABEL = (3, 7, 11, 15, 17, 23)
PER = 48


def tensor_id(x):
    return sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def signature():
    exp = Path(__file__).resolve().parent
    lib = exp.parent/"src/splatgain"
    files = [exp/f"{p}.py" for p in ("v3ae_scene", "v3ah_examples", "v3w_data")]
    files += [lib/f"{p}.py" for p in ("v3ae_factors", "v3ah_choices", "v3w_dense", "v3w_field",
                                     "v3x_map", "v3z_actions")]
    return sha256("".join(digest(p) for p in files).encode()).hexdigest()


def submap(data, indices):
    ids = list(indices)
    n = len(ids)
    d = data.depth[ids].view(n, 120, 160)
    c = data.rgb[ids].view(n, 120, 160, 3)
    return pack(d, c, data.T[ids], data.K)


def evidence(src, n):
    """Disjoint camera views vote for, through, or in front of every proposed point.

    Always mask the actual admitting camera, even for repeated poses.
    """
    data, field, owner = src.data, src.field, src.owner
    poses = data.T
    order = torch.arange(n, device=owner.device)
    dist = torch.cdist(poses[:, :3, 3], poses[:, :3, 3]) + 1.5*(1.-poses[:, :3, 2]@poses[:, :3, 2].T)
    dist[order, order] = torch.inf
    nearest = dist.argsort(dim=1, stable=True)[:, :min(12, n-1)]
    assert not torch.any(nearest == order[:, None])
    batch = []
    for start in range(0, len(field), 8192):
        g = field[start:start+8192]
        who = owner[start:start+8192]//SLOTS
        views = nearest[who]
        xyz = torch.einsum("bkd,bkde->bke", g[:, None, :3]-poses[views, :3, 3], poses[views, :3, :3])
        z = xyz[:, :, 2]
        uv = xyz[:, :, :2]/z.clamp_min(.1)[:, :, None]*data.K.diagonal()[:2] + data.K[:2, 2]
        u, v = uv.round().long().unbind(-1)
        inside = (z>.1) & (u>=0) & (u<160) & (v>=0) & (v<120)
        pix = (160*v+u).clamp(0, 19199)
        depth = data.depth[views, pix]
        ok = inside & (depth>0.)
        tol = (.025+.008*depth.square()).clamp_max(.15)
        delta = (depth-z)/tol
        hit = ok*torch.exp(-.5*delta.square())
        front = ok & (delta>1.6)
        behind = ok & (delta<-1.6)
        color = (g[:, None, 11:] - data.rgb[views, pix]).abs().mean(-1)
        edge = data.edge[views, pix]
        feats = torch.stack([inside, ok, hit, hit*edge, front, front*edge, behind, hit*color], 2).float()
        packet = torch.cat([feats.mean(1), hit.amax(1, keepdim=True),
                            g[:, 7:8]*50., g[:, 10:14]], 1)
        batch.append(packet)
    values = torch.cat(batch)
    sums = field.new_zeros((n*SLOTS, values.size(1))).index_add_(0, owner, values)
    count = torch.bincount(owner, minlength=n*SLOTS)
    feature = torch.cat([sums/count[:, None].clamp_min(1), count[:, None].float()/8.], 1)
    return feature.view(n, 192, -1), count > 0


@torch.no_grad()
def example(data, *, source=None):
    src = construct(data) if source is None else source
    assert src.data is data
    n = len(data.T)
    stats, active = evidence(src, n)
    b = prepare(src.factors, active)
    local = b.local.reshape(n, 192, 4)
    # All models see the same local evidence and unconditioned diagonal. Only the
    # in-layer computation can turn the other, changing choices into messages.
    per_pixel = torch.cat((data.rgb, data.normal, data.edge[..., None], data.smooth[..., None].float(),
                           data.depth[..., None]/4., data.valid[..., None].float(),
                           src.initial.view(n, 19200, 5)), 2)
    cells = tiles(per_pixel)
    shape = (n, 192, -1)
    aux = torch.cat((b.diag.log1p().view(shape), b.direct.asinh().view(shape),
                     src.factors.d.asinh().view(shape), local.asinh()), 2)
    features = torch.cat((cells.mean(2), cells.std(2, correction=0), stats, aux), 2).contiguous()
    assert torch.isfinite(features).all() and torch.isfinite(b.white).all()
    return {"board": vars(b), "field": src.field, "direction": src.direction, "owner": src.owner,
            "T": data.T, "K": data.K, "features": features, "old": src.count}


def target(data, seq):
    depth = data.depth[list(seq)].view(-1, 120, 160)
    importance = []
    for d in depth.cpu().numpy().astype("d"):
        ridge, side = separated(d, 1)
        extra, flank = separated(d, 2)
        importance.append(1.+5.*(ridge|extra)+2.*(side|flank))
    return dict(depth=depth, rgb=data.rgb[list(seq)].view(-1, 120, 160, 3), T=data.T[list(seq)],
                weight=depth.new_tensor(np.stack(importance)))


def material(inputs, device):
    src = SimpleNamespace(**{k: inputs[k].to(device) for k in ("field","direction","owner")})
    src.data = SimpleNamespace(T=inputs["T"].to(device), K=inputs["K"].to(device))
    src.count = inputs["old"]
    b = Board(**inputs["board"]).to(device)
    return src, b, inputs["features"].to(device)


def stored(path, inputs):
    def host(t):
        if torch.is_tensor(t):
            return t.cpu()
        return {k: host(v) for k, v in t.items()} if isinstance(t, dict) else t
    stage = path.with_suffix(".part")
    torch.save(host(inputs), stage)
    stage.replace(path)


def build(s):
    if s not in TRAIN or set(IN) & set(LABEL):
        raise ValueError("training sources only")
    data, meta = load("smooth", s)
    folder = ROOT/"examples"/s
    folder.mkdir(exist_ok=True, parents=True)
    anchors = np.linspace(0, len(data.T)-max(LABEL)-1, PER, dtype=int).tolist()
    assert len(set(anchors)) == PER and anchors[0] == 0
    code = signature()
    receipts = []
    for j, first in enumerate(anchors):
        use = [first+i for i in IN]
        truth = [first+i for i in LABEL]
        assert set(use).isdisjoint(truth) and max(truth) < len(data.T)
        file = folder/f"{j:03d}.pt"
        dest = folder/f"{j:03d}.csv"
        if dest.exists():
            r, = read(dest)
            assert r["sha"] == digest(file) and r["code"] == code and r["sensor"] == meta["sensor"]
        else:
            # Form and freeze the decision input before selecting labels.
            inputs = example(submap(data, use))
            fid = tensor_id(inputs["features"])
            inputs["target"] = target(data, truth)
            stored(file, inputs)
            r = dict(**meta, example=j, first=first, visible=len(use), targets=len(truth),
                     code=code, library=digest(LIB), features=fid, dimension=inputs["features"].size(-1),
                     centers=tensor_id(inputs["field"]), addresses=tensor_id(inputs["owner"]),
                     base=inputs["old"], reserve=len(inputs["field"])-inputs["old"],
                     sha=digest(file), bytes=file.stat().st_size)
            publish(folder, file.stem, [r])
        receipts.append(r)
        if j % 8 == 7:
            print(s, j+1, r["base"], r["reserve"], r["bytes"], flush=True)
    publish(folder, "records", receipts)


def audit():
    records = []
    code = signature()
    for s in TRAIN:
        root = ROOT/"examples"/s
        rows = read(root/"records.csv")
        assert len(rows) == PER
        for i, row in enumerate(rows):
            assert row["scene"] == s and row["code"] == code and row["library"] == digest(LIB)
            assert int(row["example"]) == i and int(row["visible"]) == len(IN)
            assert int(row["targets"]) == len(LABEL) and int(row["reserve"]) > 0
            assert row["sha"] == digest(root/f"{i:03d}.pt")
        records.extend(rows)
    assert len({row["features"] for row in records}) == PER*len(TRAIN)
    OUT.mkdir(exist_ok=True, parents=True)
    publish(OUT, "examples", records)
    print("boards", len(records), records[0]["dimension"], sum(int(r["bytes"]) for r in records))


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1] == "audit":
        audit()
    else:
        torch.cuda.set_per_process_memory_fraction(.055)
        build(sys.argv[1])
