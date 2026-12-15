"""Single-process camera-only stream to rendered host images. Evaluation is separate."""
from pathlib import Path
import argparse
import json
import sys
from time import perf_counter_ns

import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from splatgain.stream import RGBDStream, read_frames, render_current
from splatgain.real.sequence import digest
from splatgain.tiled import Tiled

NAMES = ("bonn","desk","hall","kitchen")


def elapsed(t):
    return (perf_counter_ns()-t)/1e6


def run(sensor,root,backend):
    cv2.setRNGSeed(2407)
    stream = RGBDStream(stride=4,max_additions=3072)
    records = []
    with sensor.open(encoding="utf8") as file:
        items = read_frames(file,root)
        while True:
            t = perf_counter_ns()
            try:
                f = next(items)
            except StopIteration:
                break
            decode = elapsed(t)
            obs = stream.push(f)
            update = elapsed(t)-decode
            row = dict(uid=f.uid,status=obs["status"],decode_ms=decode,track_map_ms=update)
            if obs["committed"]:
                im,_,timing = render_current(stream,f,backend)
                row.update(ms=elapsed(t),points=len(stream.mapper.counts),render_ms=timing["total_ms"],
                           device_bytes=timing["device_bytes"])
                if im.shape!=(480,640,6) or not np.isfinite(im).all():
                    raise ValueError("incomplete frame")
                row.update(image_hash=digest(im),pose_hash=digest(stream.tracker.pose))
            else:
                row.update(ms=elapsed(t),render_ms=0)
            records.append(row)
    times = [r["ms"] for r in records]
    return dict(events=records,final_hash=stream.mapper.fingerprint,accepted=stream.mapper.frames,
                total_ms=sum(times),p50=float(np.median(times)),p95=float(np.percentile(times,95)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"work")
    p.add_argument("--sensors",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh path")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    start = perf_counter_ns()
    backend = Tiled("cuda")
    result = dict(scope="Sequential stream replay, 640x480 host RGB-D to 640x480 rendered host arrays. No query.",
                  stride=4,quota=3072,numpy=np.__version__,cv2=cv2.__version__,torch=str(torch.__version__),
                  backend_load_ms=elapsed(start),runs=[])
    for order in (NAMES,NAMES[::-1]):
        rows = {}
        for k in order:
            r = rows[k] = run(args.sensors/(k+".jsonl"),args.root,backend)
            print(k,r["accepted"],r["total_ms"],r["p50"],r["p95"],flush=True)
            if result["runs"]:
                previous = result["runs"][0][k]
                if (previous["final_hash"]!=r["final_hash"] or
                    [(v["uid"],v["status"],v.get("pose_hash"),v.get("image_hash")) for v in previous["events"]] !=
                    [(v["uid"],v["status"],v.get("pose_hash"),v.get("image_hash")) for v in r["events"]]):
                    raise AssertionError("stream repeat changed")
        result["runs"].append(rows)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
