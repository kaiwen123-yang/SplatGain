"""Replay timed RGB-D with CPU fusion, CPU editing and 640x480 CPU or CUDA rendering."""
from argparse import ArgumentParser, Namespace
from bisect import bisect_right
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns, sleep

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from splatgain.async_map import AsyncMap
from splatgain.real.sequence import Sequence, digest
from splatgain.real import bonn

ROOMS = dict(bonn="real/bonn", vista_new="b2/extra/vista_new")
ARMS = ("keep", "sync_attention", "async_local", "async_attention", "async_mlp")
CLOCKS = ("capture", "pressure", "slow")
TIMES = ("rgb", "pair", "decode", "decoded", "start_push", "end_push", "preview",
         "enqueue", "read", "render", "discarded", "start_edit", "end_edit", "commit")
FIELDS = ("room", "clock", "order", "arm", "frame", "uid", "backlog", "valid", "points",
          "edit", "carried", "retired", "selected", "changed", "output", "refined", "superseded",
          "sensor10", "rgb_mse", "reason", "actions", "cohort", *TIMES)


def input_packets(root, name):
    """Return source metadata, and a decoder that is called only after both packet releases."""
    import cv2
    from splatgain.stream import SensorFrame
    if name == "bonn":
        folder = root/"static_close_far"
        t, rgb = bonn._images(folder, "rgb")
        z, depth = bonn._images(folder, "depth")
        mx, my = cv2.initUndistortRectifyMap(bonn.K, bonn.DIST, None, bonn.K, (640, 480), cv2.CV_32FC1)
        rays = bonn._depth_rays()
        packets, seen = [], set()
        for n, i in enumerate(bonn.CLIP):
            if n % 4 == 3:
                continue
            j = int(np.argmin(abs(z-t[i])))
            if abs(z[j]-t[i]) > .02 or j in seen:
                raise ValueError("depth pairing")
            seen.add(j)
            packets.append((f"{i:04d}", float(t[i]), float(z[j]), folder/rgb[i], folder/depth[j], bonn.K))
    else:
        raw = (root/"sequence.json").read_bytes()
        locked = json.loads((ROOT/"results/s6/follow11/vista_new.json").read_bytes())
        if sha256(raw).hexdigest() != locked["manifest"]:
            raise ValueError("different corridor manifest")
        packets = [(r["id"], r["timestamp"], r["timestamp"], root/r["rgb"], root/r["depth"], np.array(r["K"]))
                   for r in json.loads(raw)["frames"] if r["role"] == "map" and r["depth_scale"] == 1000.]
    if len(packets) != (24 if name == "bonn" else 18):
        raise ValueError("incomplete sensor stream")

    def decode(packet):
        uid, timestamp, _, rgb_path, depth_path, K = packet
        image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        codes = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if (image is None or codes is None or codes.dtype != np.uint16 or
                image.shape != (480, 640, 3) or codes.shape != (480, 640)):
            raise ValueError("invalid RGB-D packet")
        if name == "bonn":
            image = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
            depth = bonn.align_depth(codes, rays, np.eye(4), np.eye(4))
        else:
            depth = codes.astype(np.float32)/1000.
        depth = np.rint(1000*np.where((depth >= .12) & (depth <= 8.), depth, 0.))/1000.
        return SensorFrame(uid, timestamp, K.copy(), image[:, :, ::-1].astype(np.float32)/255., depth)
    return packets, decode


def schedule(packets, clock):
    """Wall clocks in integer nanoseconds. Preserve the original RGB-depth gap at high load."""
    if clock not in CLOCKS:
        raise ValueError("clock")
    hz = 30 if clock == "pressure" else 1
    rgb = [round(((p[1]-packets[0][1]) if clock == "capture" else i/hz)*1e9)
           for i, p in enumerate(packets)]
    pair = [t + max(0, round((p[2]-p[1])*1e9)) for t, p in zip(rgb, packets, strict=True)]
    if (np.diff(rgb) <= 0).any() or (np.diff(pair) <= 0).any():
        raise ValueError("nonmonotone input")
    return rgb, pair


def pull(engine, backend, arm, name, clock, order, packets, decode):
    import cv2
    from splatgain.stream import RGBDStream
    cv2.setRNGSeed(2407)
    live = AsyncMap(RGBDStream(stride=4, max_additions=3072), engine, backend,
                    asynchronous=arm.startswith("async_"))
    rgb, pair = schedule(packets, clock)
    rows, items, versions = [], [], []
    start = perf_counter_ns()
    try:
        for i, packet in enumerate(packets):
            target = start + pair[i]
            while (remaining := target - perf_counter_ns()) > 0:
                sleep(remaining / 1e9)
            before = perf_counter_ns()
            f = decode(packet)
            decoded = perf_counter_ns()
            row = dict(room=name, clock=clock, order=order, arm=arm, frame=i+1, uid=f.uid,
                       rgb=start+rgb[i], pair=target, decode=before, decoded=decoded,
                       backlog=bisect_right(pair, before-start)-i-1, valid=int((f.depth > 0).sum()))
            rows.append(row)
            items.append(f)
            versions.append(live.push(i+1, f, row))
    finally:
        live.close()
    committed = []
    for row in rows:
        committed.append(row.pop("committed_version", None))
        for k in TIMES:
            if k in row:
                row[k] -= start
    inputs = digest(*(digest(f.K, f.rgb, f.depth).encode() for f in items))
    centres = digest(*(digest(*(v.field[k] for k in ("ids", "center", "rgb"))).encode()
                       for v in versions if v is not None))
    return rows, versions, committed, (inputs, centres)


def latest(rows, stop, deadline=None):
    """Resolve only map versions published before the query, never an unseen frame."""
    for i in reversed(range(stop)):
        row = rows[i]
        for key in ("commit", "preview"):
            if key in row and (deadline is None or row[key] <= deadline):
                return i, key
    return -1, "empty"


def evaluate(root, name, clock, rows, previews, committed, renderer, cache):
    """Read held views after the entire online path has drained."""
    seq = Sequence(root/"sequence.json", 1)
    origin = np.linalg.inv(np.asarray(seq.maps[0]["T_wc"]))
    queries = seq.scoring()
    if [r["uid"] for r in rows] != [r["id"] for r in seq.maps] or len(rows) != 3*len(queries):
        raise ValueError("query mismatch")
    for j, q in enumerate(queries):
        count = 3*j+3
        if sum(r["timestamp"] < q.time for r in seq.maps) != count:
            raise ValueError("query timing")
        deadline = (round((q.time-seq.maps[0]["timestamp"])*1e9) if clock == "capture"
                    else round(count/(30 if clock == "pressure" else 1)*1e9))
        T = origin @ q.pose
        T[:3, 3] *= 1 if name == "bonn" else .256
        valid = q.depth > 0
        for readout, limit in (("prefix", None), ("deadline", deadline)):
            i, version = latest(rows, count, limit)
            good = good5 = 0
            mse = ""
            if i >= 0:
                snapshot = (committed if version == "commit" else previews)[i]
                key = (j, digest(*(snapshot.field[k] for k in sorted(snapshot.field))))
                if key not in cache:
                    im = renderer(snapshot.field, q.K, T, q.size)[0]
                    gap = np.abs(im[..., 5] - q.depth)
                    mask = valid & (im[..., 5] > 0)
                    cache[key] = (int((mask & (gap <= .1)).sum()), int((mask & (gap <= .05)).sum()),
                                  float(np.square(im[..., :3] - q.rgb).mean()))
                good, good5, mse = cache[key]
            yield dict(room=name, clock=clock, order=rows[0]["order"], arm=rows[0]["arm"],
                       query=q.uid, readout=readout, expected=count, latest=i+1, version=version,
                       deadline=deadline, valid=int(valid.sum()), correct10=good, correct5=good5, mse=mse)


def save(path, rows, fields=None):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    import cv2
    import torch
    from experiments.s6_decisions import load
    from splatgain.multiview import Probe
    from splatgain.online import StreamPolicy
    from splatgain.tiled import Tiled
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT/"work")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rooms", nargs="+", choices=ROOMS, default=list(ROOMS))
    p.add_argument("--clocks", nargs="+", choices=CLOCKS, default=list(CLOCKS))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--orders", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    prefix = "async_cuda_" if a.device == "cuda" else "async_"
    paths = [a.output/(prefix+k+".csv") for k in ("frames", "queries", "inputs")]
    if any(path.exists() for path in paths):
        p.error("fresh receipts required")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    native = a.work/"s8/async/native"
    renderer, probe = Tiled(a.device, build_dir=native), Probe(native)
    folders = Namespace(local=a.work/"s5/local01", upper=a.work/"s5/gate01", gate=a.work/"s6/gate01",
                        value=a.work/"s6/value01", experts=a.work/"s6/experts01")
    frames, queries, inputs = [], [], []
    for name in a.rooms:
        root = a.work/ROOMS[name]
        packets, decode = input_packets(root, name)
        restored = load(folders, name, 11)
        nets = {k: restored[k] for k in ("base", "gates", "experts", "cost")}
        nets["values"] = {}
        cache, original = {}, None
        for clock in a.clocks:
            for order in a.orders:
                for arm in (a.arms if order == 1 else a.arms[::-1]):
                    rule = "base" if arm == "async_local" else "fixed"
                    kind = "mlp" if arm == "async_mlp" else "attention"
                    engine = (None if arm == "keep" else
                              StreamPolicy(nets, probe, 11, (rule, kind, "normal"), "middle2"))
                    rows, base, finals, checks = pull(engine, renderer, arm, name, clock, order, packets, decode)
                    if original is None:
                        original = checks
                    if checks != original:
                        raise ValueError("packet or fused centre drift")
                    frames.extend(rows)
                    inputs.append(dict(room=name, clock=clock, order=order, arm=arm,
                                       packets=checks[0], centres=checks[1]))
                    print(name, clock, order, arm, "complete", sum(r["output"]=="complete" for r in rows),
                          "committed", sum(r["edit"]=="committed" for r in rows), flush=True)
                    queries.extend(evaluate(root, name, clock, rows, base, finals, renderer, cache))
                print(name, clock, order, "sealed", flush=True)
    save(paths[0], frames, FIELDS)
    save(paths[1], queries)
    save(paths[2], inputs)


if __name__ == "__main__":
    main()
