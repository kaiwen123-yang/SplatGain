"""Isolated v8 inputs and two independently quantised, free-standing Gaussian layers."""
from pathlib import Path
import hashlib
import json
import os
import struct

import numpy as np
import torch
from lz4.frame import decompress

from experiments.v4_queue import ROOT, sha
from experiments.v4_sources import legacy, preload, read
from experiments.v5_packets import inputs
from splatgain.v5_wire import encode, decode


V7 = Path(os.environ["SG_V7"])
COR = Path(os.environ["COR"])
assert ROOT.resolve() != V7.resolve()
FOLDS = ("1", "2", "3")
PHASES = ("sparse", "dense")


def init():
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.14)
    preload()


def gpu(x, dtype=torch.float):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device="cuda")


def original(n):
    assert str(n) in FOLDS
    home = V7 / "return_quality/direct/maps" / ("lap" + str(n))
    entry, = [r for r in json.loads((home / "sealed.json").read_text()) if r["arm"] == "joint_empty"]
    path = home / "joint_empty.sgx"
    assert sha(path) == entry["field"]
    return path.read_bytes()


def baseline(n):
    assert str(n) in FOLDS
    home = V7 / "corridor_cause/banks" / str(n)
    rec, = [r for r in json.loads((home / "sealed.json").read_text()) if r["arm"] == "dense_visible"]
    p = home / "dense_visible.bin"
    assert sha(p) == rec["field"] and p.stat().st_size == len(original(n)) - 4
    return p.read_bytes()


def parts(data):
    length, = struct.unpack_from("<I", data)
    return decode(data[4:4 + length]), decode(data[4 + length:])


def pack(a, b):
    first = encode(a)
    return struct.pack("<I", len(first)) + first + encode(b)


def store(home, name, data, budget):
    if len(data) != budget:
        raise ValueError("size differs from paired two-bank map")
    parts(data)
    f = home / (name + ".bin")
    if f.exists():
        if f.read_bytes() != data:
            raise ValueError("refusing to overwrite a different field")
    else:
        f.with_suffix(".writing").write_bytes(data)
        f.with_suffix(".writing").replace(f)
    assert f.read_bytes() == data
    return dict(arm=name, field=sha(f), size=len(data))


def reopen(home, expected):
    records = json.loads((home / "sealed.json").read_text())
    assert [r["arm"] for r in records] == list(expected)
    for r in records:
        f = home / (r["arm"] + ".bin")
        assert sha(f) == r["field"] and f.stat().st_size == r["size"]
        yield r["arm"], f.read_bytes()


def writes(n, phase):
    """Access only the two writing traversals, never the evaluation camera service."""
    assert str(n) in FOLDS and phase in PHASES
    n = int(n)
    with legacy():
        from experiments.v3j_protocol import keep, lap
    p = COR / "paths" / str(n)
    with np.load(p / "track.npz") as a:
        ids, T = a["ids"], a["poses"]
    assert np.array_equal(ids, keep(n)) and all(lap(i) != n for i in ids)
    K = np.load(p / "K.npy")
    k = tuple(float(f) for f in K.ravel()[[0, 4, 2, 5]])
    if phase == "sparse":
        use = (ids % 32) == 0
        ids, T = ids[use], T[use]
        c, z, keys, poses, _ = inputs(V7 / "inputs" / ("lap" + str(n)))
        assert np.allclose(keys, k, atol=1.e-5, rtol=0.) and np.allclose(poses, T, atol=1.e-10, rtol=0.)
        assert not (z % 5).any()
        rgb = gpu(c, torch.uint8)
        depth = gpu(z.astype("i") // 5, torch.int32)
    else:
        checks = {int(r["id"]): r["sha"] for r in read(p / "list.csv")}
        rgb = torch.empty((len(ids), 480, 640, 3), device="cuda", dtype=torch.uint8)
        depth = torch.empty((len(ids), 480, 640), device="cuda", dtype=torch.int32)
        for j, i in enumerate(ids):
            raw = decompress((p / "frames" / str(i)).read_bytes())
            assert len(raw) == 1536000 and hashlib.sha256(raw).hexdigest() == checks[i]
            rgb[j].copy_(torch.from_numpy(np.frombuffer(raw, "u1", count=921600).reshape(480, 640, 3).copy()))
            depth[j].copy_(torch.from_numpy(np.frombuffer(raw, "<u2", offset=921600).reshape(480, 640).astype("i")))
    labels = np.array([lap(i) for i in ids])
    assert set(labels) == {1, 2, 3} - {n}
    return gpu(T), k, depth, rgb, gpu(labels != labels[0], torch.long)
