"""Stage 2 tracking only. Ground truth is never opened by this program."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from splatgain.v3b_track import Frontend
from splatgain.v3.tum import pairs, role
from splatgain.stream import read_frames
from splatgain.v3_track import change
from experiments.s9_report import save
from experiments.v3_track import dump, rectangular
from experiments.s8_joint import setup


def run(root, out, mode, horizon, capacity, stride, attach):
    setup()
    cv2.setRNGSeed(0)
    out.mkdir(parents=True, exist_ok=False)
    packets, _ = pairs(root)
    if mode in ("fast", "fast_direct"):
        from splatgain.v3b_track_fast import FastFrontend
        front = FastFrontend(horizon=horizon, capacity=capacity, loop_stride=stride,
                             direct_full=mode == "fast_direct")
    else:
        front = Frontend(mode, horizon=horizon, capacity=capacity, loop_stride=stride)
    if attach:
        from experiments.s8_joint import low
        from splatgain.seedmap import SeedMap
        model = SeedMap(max_additions=3072)
    written, rows, decisions, corrections, proposals = {}, [], [], [], []
    started = perf_counter()
    for i, (t, d, line) in enumerate(packets):
        if role(i, 40) != "sensor":
            continue
        begin = perf_counter()
        f = next(read_frames([line], root))
        ready = perf_counter()
        if attach and i % 8 == 0 and written:
            front.attach_map(model)
        T, revisions, event = front.push(i, f)
        event.update(decode_ms=(ready-begin)*1000, sensor_ms=(perf_counter()-begin)*1000)
        row = dict(index=i, rgb_time=t, depth_time=d, status=event["status"],
                   T_wc=dump(T) if T is not None else "",
                   carry=dump(front.last_carry) if T is not None else "")
        rows.append(row)
        decisions.append(dict(index=i, **event))
        proposals.extend(dict(index=i, **p) for p in front.last_candidates)
        if revisions and (T is None or i % 8):
            raise AssertionError("invalid revision trigger")
        for k, new in sorted(revisions.items()):
            if k not in written or k >= i or i-k > 8*horizon:
                raise AssertionError("invalid historical anchor")
            m, rad = change(written[k], new)
            corrections.append(dict(index=i, anchor=k, age=i-k, shift_mm=m*1000,
                                    turn_deg=np.degrees(rad), before=dump(written[k]), after=dump(new)))
            written[k] = new
        if T is not None and i % 8 == 0:
            written[i] = T
            if attach:
                # This ablation freezes the old map. No previous Gaussian is re-anchored.
                model.update(low(f, T))
        if i % 160 == 0:
            print(i, len(written), len(corrections), event["status"], flush=True)
    save(out/"track.csv", rows)
    save(out/"events.csv", rectangular(decisions))
    if corrections:
        save(out/"revisions.csv", corrections)
    if proposals:
        save(out/"loops.csv", rectangular(proposals))
    save(out/"final.csv", [dict(index=i, T_wc=dump(T)) for i, T in written.items()])
    summary = dict(scene=root.name, mode=mode, horizon=horizon, capacity=capacity, stride=stride,
                   map=int(attach), attempts=len(rows), accepted=sum(r["accepted"] for r in decisions),
                   writes=len(written), revisions=len(corrections), proposals=len(proposals),
                   elapsed_s=perf_counter()-started)
    save(out/"done.csv", [summary])
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--mode", choices=Frontend.MODES+("fast", "fast_direct"), default="full")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--capacity", type=int, default=160)
    p.add_argument("--stride", type=int)
    p.add_argument("--map", action="store_true")
    a = p.parse_args()
    stride = a.stride if a.stride is not None else (32 if a.mode.startswith("fast") else 16)
    run(a.root, a.out, a.mode, a.horizon, a.capacity, stride, a.map)
