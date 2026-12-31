"""Data for the grouped update. Training labels exist only in the original TUM fitting windows."""
import os
import sys
import json
from time import perf_counter
import numpy as np
import torch

from experiments.v4_queue import ROOT, run, atomic, sha
from experiments.v4_controls import save
from experiments.v4_sources import TUM, ETH, SCAN, read
from experiments.v5_packets import inputs
from experiments.v8_store import V7, gpu, init, writes, baseline, parts, pack as encode
from splatgain.v8_groups import proposals, pack
from splatgain.v8_witness import evidence


TRAIN = tuple(f"fit{i}_{j:02d}" for i in range(3) for j in range(20))
DIAGNOSTIC = tuple(f"fit{i}_{j:02d}" for i in range(3) for j in (22, 23))
LAPS = ("lap1", "lap2", "lap3")
DEV = TUM + SCAN + ETH + LAPS
STORE = ROOT / "group_data"
assert not set(TRAIN) & set(DIAGNOSTIC) and not set(DEV) & set(TRAIN + DIAGNOSTIC)


def public_stream(s):
    assert s in TRAIN + DIAGNOSTIC + DEV and s not in LAPS
    c, z, k, t, init_g = inputs(V7 / "inputs" / s)
    labels = gpu(np.arange(len(t)) >= len(t)//2, torch.long)
    rgb = gpu(c, torch.uint8)
    depth = gpu(np.rint(z.astype("f") * .2).astype("i"), torch.int32)
    T = gpu(t)
    new = proposals(T, k, depth, rgb, int(1.65*len(init_g)))
    raw = encode(init_g, new.cpu().numpy())
    return raw, (T, k, depth, rgb, labels)


def write_features(s):
    if s in LAPS:
        n = s[-1]
        raw = baseline(n)
        stream = writes(n, "sparse")
        rec = json.loads((ROOT / "receipts" / f"reobserve_sparse_{n}.json").read_text())
        name = f"reobserve/sparse/{n}/source.pt"
        assert rec["exit"] == 0 and sha(ROOT / name) == rec["outputs"][name]
        ev = [v.cuda() for v in torch.load(ROOT / name, weights_only=True, map_location="cpu")]
    else:
        raw, stream = public_stream(s)
        count = min(8, len(stream[0])//2)
        ev = [evidence(gpu(g), *stream, count=count) for g in parts(raw)]
    a, b = [gpu(v) for v in parts(raw)]
    blob = pack(a, b, *ev, *stream[:4], cap=12 if s in TRAIN + DIAGNOSTIC else 0)
    return raw, blob, (a, b), ev, len(stream[0])


def labels(s, g, ids, direction):
    assert s in TRAIN + DIAGNOSTIC
    path = V7 / "inputs" / s
    f = path / "target.npz"
    assert sha(f) == json.loads((path/"seal.json").read_text())["files"][f.name]
    with np.load(f, allow_pickle=False) as v:
        poses, c, d = v["T"], v["rgb"], v["z"]
    assert len(poses) == 6
    v = evidence(g, gpu(poses), (525., 525., 319.5, 239.5), gpu(np.rint(d*.2).astype("i"), torch.int32),
                 gpu(c, torch.uint8), gpu(np.arange(6) >= 3, torch.long), count=3)
    e = v[ids]
    positive, negative = e[..., 0], e[..., 1]
    prob = (positive + .18) / (positive + negative + .36)
    valid = (positive + negative).clamp_max(1.)
    shift = (e[..., 6:9]*direction).sum(-1) / direction.square().sum(-1) / .06
    return torch.stack([prob, valid, shift.clamp(-1., 1.), positive.clamp_max(1.)], -1)


@torch.inference_mode()
def make(s, dest):
    init()
    t = perf_counter()
    raw, batch, (a,b), ev, frames = write_features(s)
    torch.cuda.synchronize()
    build_s = perf_counter() - t
    ids = batch["ids"]
    meta = dict(scene=s, frames=frames, groups=len(ids), old=len(a), new=len(b),
                used_old=ids[..., 0].unique().numel(), used_new=ids[..., 1].unique().numel(),
                feature_s=build_s, peak=torch.cuda.max_memory_allocated())
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=False)
        (dest/"input.bin").write_bytes(raw)
        torch.save({k:v.cpu() for k,v in batch.items()}, dest/"batch.pt")
    # The feature tensor and map are finalized before opening any supervisory views.
    if s in TRAIN + DIAGNOSTIC:
        target = torch.stack([labels(s, g, ids[..., i], batch["direction"]) for i,g in enumerate((a,b))], -2)
        meta.update(visible=int((target[..., 1] > 0).sum()), reliable=int((target[..., 3] > 0).sum()))
        assert torch.isfinite(target).all() and meta["visible"] > 0
        if dest is not None:
            torch.save(target.cpu(), dest/"labels.pt")
    print(meta, flush=True)
    if dest is not None:
        atomic(dest/"ready.json", dict(meta=meta, files={f.name:sha(f) for f in dest.iterdir()}))
    return batch, (a,b)


def verify(s):
    assert s in TRAIN + DIAGNOSTIC + DEV
    root = STORE / s
    meta = json.loads((root/"ready.json").read_text())
    expected = {"input.bin", "batch.pt"}
    if s in TRAIN + DIAGNOSTIC:
        expected.add("labels.pt")
    assert set(meta["files"]) == expected
    assert all(sha(root / f) == v for f,v in meta["files"].items())
    return meta["meta"]


def launch():
    work = {}
    for s in TRAIN + DIAGNOSTIC + DEV:
        expected = ["input.bin", "batch.pt", "ready.json"]
        if s not in DEV:
            expected.append("labels.pt")
        work[s] = (set(), "v8_data", [s], [f"group_data/{s}/{f}" for f in expected])
    run("group_data", work, 5)
    save("training_inputs", [verify(s) for s in TRAIN + DIAGNOSTIC])
    save("mapping_inputs", [verify(s) for s in DEV])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        key, = sys.argv[1:]
        assert key in TRAIN + DIAGNOSTIC + DEV
        make(key, STORE / key)
    else:
        launch()
