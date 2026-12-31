"""No scoring dependencies. Every variant is written to a separately authenticated two-layer file."""
from hashlib import sha256
import os
from time import perf_counter
import sys
import numpy as np
import torch

from experiments.v4_queue import ROOT, atomic
from experiments.v4_controls import save
from experiments.v8_data import STORE, DEV, verify
from experiments.v8_learn import restore, KINDS, SEEDS
from experiments.v8_store import parts, gpu, init, store
from splatgain.v5_wire import TYPE, HEADER, decode
from splatgain.v8_apply import infer, apply


HOME = ROOT / "ray_fields"
CONTROLS = ("analytic",)
VARIANTS = ("mute", "fixed", "nobias", "swap", "mismatch")
LEARNED = tuple(f"{kind}_{seed}" for seed in SEEDS for kind in KINDS)
ARMS = (*CONTROLS, *LEARNED, *VARIANTS)


def replace(data, g, mask):
    """Lock the spatial codebook. Unselected points, rotations and colours stay byte-identical."""
    raw = bytearray(data)
    _, n, *bounds = HEADER.unpack_from(data)
    assert n == len(g) == len(mask) and np.isfinite(g).all()
    a, b = np.array(bounds, dtype=np.float64).reshape(2, 3)
    view = np.frombuffer(raw, TYPE, n, HEADER.size)
    chosen = g[mask]
    coordinate = (chosen[:, :3].astype("d") - a) / np.where(b > a, b-a, 1.)
    view["p"][mask] = np.rint(coordinate.clip(0., 1.) * 65535.)
    view["s"][mask] = chosen[:, 7:10]
    view["rgba"][mask, 0] = np.rint(chosen[:, 10] * 255.)
    raw[-32:] = sha256(raw[:-32]).digest()
    return bytes(raw)


def commit(data, pair, counts):
    cut = int.from_bytes(data[:4], "little") + 4
    buf, changed = [], []
    for chunk, g, n in zip((data[4:cut], data[cut:]), pair, counts, strict=True):
        mask = n.cpu().numpy() > 0
        item = replace(chunk, g.cpu().numpy(), mask)
        old, new = (np.frombuffer(s, dtype="V20", count=len(n), offset=HEADER.size) for s in (chunk, item))
        different = old != new
        assert not different[~mask].any()
        assert np.isfinite(decode(item)).all()
        changed.append(int(different.sum()))
        buf.append(item)
    return data[:4] + b"".join(buf), changed


def inputs(s):
    assert s in DEV
    verify(s)
    data = (STORE/s/"input.bin").read_bytes()
    pair = [gpu(v) for v in parts(data)]
    batch = torch.load(STORE/s/"batch.pt", map_location="cpu", weights_only=True)
    assert set(batch) == {"x", "r", "j", "b", "ids", "direction", "camera"}
    return data, pair, {k:v.cuda() for k,v in batch.items()}


@torch.inference_mode()
def write(s):
    init()
    out = HOME / s
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    raw, pair, batch = inputs(s)
    torch.cuda.synchronize()
    input_s = perf_counter()-start
    records, clocks = [], []
    saved = {}
    for arm in ARMS:
        start = perf_counter()
        variant = "live"
        if arm == "analytic":
            model = None
        elif arm in VARIANTS:
            model = saved["joint_11"]
            variant = arm if arm != "mismatch" else "live"
        else:
            kind, seed = arm.rsplit("_", 1)
            model = restore(kind, int(seed))
            if arm == "joint_11":
                saved[arm] = model
        torch.cuda.synchronize()
        t = perf_counter()
        y = infer(batch, model, variant)
        fields, cnt = apply(pair, batch, y, swap=arm == "mismatch")
        torch.cuda.synchronize()
        mapped = perf_counter()
        data, changed = commit(raw, fields, cnt)
        records.append(store(out, arm, data, len(raw)))
        clocks.append(dict(scene=s, arm=arm, old=changed[0], new=changed[1], size=len(data),
                           read_s=input_s, load_s=t-start, infer_apply_s=mapped-t,
                           encode_verify_s=perf_counter()-mapped, allocated=torch.cuda.max_memory_allocated(),
                           mean_old=float(y[..., 0].abs().mean()),
                           mean_choice=float(y[..., 1].clamp(0, 1).mean()),
                           mean_pose_response=float(y[..., 4].abs().mean())))
        assert sum(changed) > 0
    atomic(out / "sealed.json", records)
    save("ray_write_" + s, clocks)


if __name__ == "__main__":
    os.umask(0o077)
    write(sys.argv[1])
