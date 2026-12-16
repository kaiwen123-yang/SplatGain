"""Offline edit labels from the next mapping packet. Never opens a held query."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments import s8_bridge_data as bridge
from experiments.s8_bridge_data import joint
from splatgain.window import Choice


def soft_target(counts, legal):
    """A tie for best splits a vote. No usable contrast means no vote."""
    out = np.zeros(len(legal))
    if counts is None or np.ptp(counts[legal]) == 0:
        return out
    best = legal & (counts == counts[legal].max())
    out[best] = 1./best.sum()
    return out


def track(items):
    import cv2
    from splatgain.stream import RGBDStream
    cv2.setRNGSeed(2407)
    system = RGBDStream(stride=4, max_additions=3072)
    poses = []
    for item in items[:3*bridge.PREFIXES+1]:
        row = system.push(item)
        if not row["committed"]:
            raise ValueError("incomplete nominal sensor trajectory")
        poses.append(np.asarray(row["pose"]))
    return poses


def scores(w, target, correction, legal, backend):
    truth = target.depth.astype(float)
    valid = (truth >= .12) & (truth <= 8.)
    totals = np.zeros(len(legal), dtype=int)
    for action in np.flatnonzero(legal):
        mapped, _ = w.write(Choice(correction, int(action), 0.))
        state = {k: v.numpy() for k, v in vars(mapped.field).items()}
        image = backend(state, target.K, target.pose, target.size)[0]
        z = image[..., 5]
        gap = np.abs(z-truth)
        totals[action] = sum(int((valid & (z > 0) & (gap <= threshold)).sum())
                             for threshold in (.05, .10))
    return totals, int(valid.sum())


def build(work, room, packet, backend):
    poses = track(joint.inputs(work, room))
    lookup = {key:i for i, key in enumerate(packet["frozen"])}
    dx, allowed = packet["dx"], packet["legal"]
    for items, t, code, w, frozen, nominal, _, _ in bridge.windows(work, room):
        if not np.array_equal(poses[t], nominal):
            raise ValueError("different nominal camera")
        idx = lookup[frozen]
        legal = allowed[idx]
        if not np.array_equal(bridge.allowed(w), legal):
            raise ValueError("candidate availability changed")
        future = t+1 < len(items)
        counts, size = None, 0
        if future:
            if not items[t+1].time > items[t].time:
                raise ValueError("noncausal packet order")
            target = joint.low(items[t+1], poses[t+1])
            counts, size = scores(w, target, dx[idx], legal, backend)
        label = soft_target(counts, legal)
        yield dict(room=room, step=t, case=code, frozen=frozen, future=int(future), rays=size,
                   **{f"score{j}":"" if counts is None else counts[j] for j in range(4)},
                   **{f"vote{j}":label[j] for j in range(4)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT/"work")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("rooms", nargs="+", choices=bridge.ROOMS)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    joint.setup()
    raster = joint.Tiled(args.device, blur_var=.09/16)
    with np.load(args.packet, allow_pickle=False) as packet:
        for room in args.rooms:
            rows = list(build(args.work, room, packet, raster))
            with (args.folder/f"{room}.csv").open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            print(room, len(rows), flush=True)
