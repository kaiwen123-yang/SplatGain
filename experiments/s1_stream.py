"""Stream only sensor records. Evaluate motion after all estimated poses have been frozen."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s1_track import CLIPS, difference, errors
from splatgain.real.sequence import digest
from splatgain.stream import read_frames, RGBDStream


def sensor_lines(info, folder):
    for r in info["frames"]:
        if r["role"]!="map":
            continue
        data = {k:r[k] for k in ("id","timestamp","K","depth_scale")}
        data.update({k:(Path(folder)/r[k]).as_posix() for k in ("rgb","depth")})
        yield json.dumps(data, allow_nan=False)


def simulate(frames, fault, gap, recovery, split, control):
    cv2.setRNGSeed(2407)
    stream = RGBDStream(recovery)
    start = len(frames)//3
    traj, rows, hashes = [], [], []
    with TemporaryDirectory() as folder:
        for i, f in enumerate(frames):
            inject = start<=i<start+gap
            if inject:
                if fault=="depth":
                    f = replace(f, depth=np.zeros_like(f.depth))
                elif fault=="rgb":
                    f = replace(f, rgb=np.zeros_like(f.rgb))
                else:
                    f = replace(f, depth=None, rgb=None)
            before = stream.mapper.fingerprint
            row = stream.push(f)
            if not row["committed"] and stream.mapper.fingerprint!=before:
                raise AssertionError("rejected frame changed map")
            if inject and row["committed"]:
                raise AssertionError("invalid RGB-D committed")
            traj.append(np.array(row["pose"]) if row["committed"] else None)
            rows.append({k:row[k] for k in ("uid","status","gap_before","local","wide") if k in row})
            if (i+1)%3==0:
                hashes.append(stream.mapper.fingerprint)
            if i+1==split:
                stream.save(Path(folder)/"resume")
                stream = RGBDStream.load(Path(folder)/"resume")
    fingerprint = digest(*[T for T in traj if T is not None])
    if not gap and (fingerprint!=control["trajectory_hash"]["joint"] or hashes!=control["map_hashes"]["joint"]):
        raise AssertionError("clean replay diverged from original joint odometry")
    result = dict(fault=fault, recovery=recovery, gap=gap, start=start if gap else None,
                  split=split, rows=rows, counts=Counter(r["status"] for r in rows),
                  trajectory_hash=fingerprint, map_hashes=hashes, commits=stream.mapper.frames)
    return result, traj


def score(info, factor, frames, result, traj, clean):
    # This function alone reads reference poses, never used in the estimates.
    poses = [np.array(r["T_wc"]) for r in info["frames"] if r["role"]=="map"]
    ref = [np.linalg.inv(poses[0])@p for p in poses]
    ref[0] = np.eye(4)
    for p in ref:
        p[:3,3] *= factor
    result["score"] = errors(traj,ref)
    if result["gap"]:
        i = result["start"]+result["gap"]
        j = next((k for k in range(i,len(traj)) if traj[k] is not None),None)
        if j is not None:
            err = difference(ref[j],traj[j])
            result["return"] = dict(uid=frames[j].uid, delay_valid_frames=j-i,
                                    seconds_from_previous=frames[j].time-frames[result["start"]-1].time,
                                    method=result["rows"][j]["status"], vs_clean=difference(clean[j],traj[j]),
                                    vs_reference=err, within_50mm_3deg=err[0]<=50. and err[1]<=3.)
        else:
            result["return"] = None


def run_clip(name, root, sensors, control):
    folder = CLIPS[name]
    info = json.loads((root/folder/"sequence.json").read_text(encoding="utf8"))
    records = list(sensor_lines(info, folder))
    if sensors is not None:
        with (sensors/f"{name}.jsonl").open("x",encoding="utf8",newline="") as f:
            f.write("\n".join(records)+"\n")
    # Cache only isolated real sensor frames for repeated interventions.
    frames = list(read_frames(records,root))
    if [digest(f.K,f.rgb,f.depth) for f in frames]!=control["input_digests"]:
        raise AssertionError("sensor inputs changed")
    runs = {}
    for label, fault, length, fallback in (
            ("clean","none",0,True), ("resumed","none",0,True),
            ("depth2","depth",2,True), ("rgb2","rgb",2,True),
            ("local4","both",4,False), ("recover4","both",4,True),
            ("local8","both",8,False), ("recover8","both",8,True)):
        split = len(frames)//2 if label=="resumed" else None
        runs[label] = simulate(frames,fault,length,fallback,split,control)
    factor = 1. if name=="bonn" else .256
    for record,traj in runs.values():
        score(info,factor,frames,record,traj,runs["clean"][1])
    print(name,{k:(v["commits"],v.get("return")) for k,(v,_) in runs.items()},flush=True)
    return dict(sensor_count=len(frames), reference_scale=factor, runs={k:r[0] for k,r in runs.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sensors",type=Path)
    p.add_argument("--root",type=Path,default=ROOT/"work")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh output")
    if args.sensors:
        args.sensors.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    controls = json.loads((ROOT/"results/s1/tracking.json").read_text(encoding="utf8"))["clips"]
    result = dict(scope="Known development clips, no poses or query data supplied to tracker, injected dropouts",
                  units="mm and degrees, first camera. start is zero-based. gap in map frames.",
                  seed=2407, cv2=cv2.__version__, numpy=np.__version__, torch=str(torch.__version__),
                  clips={n:run_clip(n,args.root,args.sensors,controls[n]) for n in CLIPS})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    main()
