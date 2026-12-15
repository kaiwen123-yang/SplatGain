"""Track unposed RGB-D map frames, then evaluate the maps on unseen cameras."""
from copy import copy
from dataclasses import replace
from pathlib import Path
import argparse
import json
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from splatgain.odometry import Observation, Tracker
from splatgain.real.sequence import Sequence, digest
from splatgain.seedmap import SeedMap
from splatgain.decision import transitions

CLIPS = {"bonn":"real/bonn","desk":"real/vista","hall":"b2/extra/vista_new",
         "kitchen":"b3/extra/vista_b3"}


def difference(reference, prediction):
    rel = np.linalg.inv(reference) @ prediction
    return [float(np.linalg.norm(rel[:3,3])*1000),
            float(np.rad2deg(np.arccos(np.clip((np.trace(rel[:3,:3])-1)*.5,-1,1))))]


def errors(poses, ref):
    absolute, step = [], []
    for i, T in enumerate(poses):
        if T is None:
            continue
        absolute.append(difference(ref[i],T))
        if i and poses[i-1] is not None:
            step.append(difference(np.linalg.inv(ref[i-1])@ref[i],
                                   np.linalg.inv(poses[i-1])@T))
    def rms(a):
        return np.sqrt(np.mean(np.square(a), axis=0)).tolist() if a else None
    return dict(tracked=len(absolute), steps=len(step), absolute_rms=rms(absolute),
                step_rms=rms(step), final=difference(ref[-1],poses[-1]) if poses[-1] is not None else None)


def estimate(raw, refine):
    cv2.setRNGSeed(2407)
    tracker = Tracker(refine)
    trajectory, logs = [], []
    for f in raw:
        # Neither tracker nor observation has an interface for the supplied pose.
        start = time.perf_counter_ns()
        p, diag = tracker.push(Observation.from_rgbd(f.time,f.K,f.rgb,f.depth))
        diag.update(frame=f.uid, ms=(time.perf_counter_ns()-start)/1e6)
        logs.append(diag)
        trajectory.append(p)
    return trajectory, logs


def build(raw, poses):
    m = SeedMap()
    states = []
    for i,(f,pose) in enumerate(zip(raw,poses,strict=True)):
        if pose is not None:
            m.update(replace(f,pose=pose))
        if i%3==2:
            states.append(copy(m))
    return states


def evaluate(states, poses, refs, queries):
    rows = []
    for i,q in enumerate(queries):
        n = 3*i+2
        images = {}
        for name, maps in states.items():
            model = maps[i]
            if model.last_time>=q.time:
                raise ValueError("not a predictive map")
            # Both gauges are for scoring only. The second removes accumulated
            # trajectory drift up to the last accepted map frame.
            for gauge in ("origin", "local"):
                if name=="given" and gauge=="local":
                    continue
                loc = q.pose
                if gauge=="local":
                    j = next(j for j in range(n,-1,-1) if poses[name][j] is not None)
                    loc = poses[name][j]@np.linalg.inv(refs[j])@q.pose
                im = model.render(replace(q,pose=loc))
                z = im.surface_depth.numpy()
                images[name+"_"+gauge] = np.where(z>0,z,np.inf)
        valid = q.depth>0
        rows.append(dict(uid=q.uid, after=n+1, depths={k:{str(cm):transitions(
            images["given_origin"][valid],v[valid],q.depth[valid],cm/100).tolist()
            for cm in (10,5)} for k,v in images.items()}))
    summary = {}
    for m in rows[0]["depths"]:
        t = np.sum([q["depths"][m]["10"] for q in rows],axis=0)
        summary[m] = dict(valid=int(t.sum()), counts=t.sum(0).tolist(),
                          correct_pct=float(t[:,1].sum()*100/t.sum()),
                          net=int(t[:,1].sum()-t[1,:].sum()))
    return rows,summary


def run(path):
    s = Sequence(path,1)
    full = s.mapping()
    if len(full)!=len(s.queries)*3 or any(
            sum(f.time<float(q["timestamp"]) for f in full) != 3*i+3 for i,q in enumerate(s.queries)):
        raise ValueError("split chronology changed")
    poses, diagnostics = {}, {}
    for name in ("pnp","joint"):
        poses[name],diagnostics[name] = estimate(full,name=="joint")
    sensors = [digest(f.K,f.rgb,f.depth) for f in full]
    first = np.linalg.inv(full[0].pose)
    ref = [first@f.pose for f in full]
    ref[0] = np.eye(4)
    del full
    scores = {name:errors(tr,ref) for name,tr in poses.items()}
    scores["stationary"] = errors([np.eye(4)]*len(ref),ref)
    small = Sequence(path,16)
    raw = small.mapping()
    maps = {k:build(raw,tr) for k,tr in dict(poses,given=ref).items()}
    fingerprints = {k:[m.fingerprint for m in seq] for k,seq in maps.items()}
    queries = [replace(q,pose=first@q.pose) for q in small.scoring()]
    rows,summary = evaluate(maps,poses,ref,queries)
    return dict(sequence=s.sha, input_digests=sensors, tracking=scores,
                trajectory_hash={k:digest(*[p for p in seq if p is not None]) for k,seq in poses.items()},
                diagnostics=diagnostics, map_hashes=fingerprints, queries=rows, summary=summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--root",type=Path,default=ROOT/"work")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    result = dict(scope="RGB-D 640x480 tracking, 40x30 mapping. Reference poses for evaluation and given control only.",
                  units="mm, degrees. First-camera gauge. Counts near, correct, far, miss.",
                  cv2=cv2.__version__, torch=str(torch.__version__), numpy=np.__version__, clips={})
    for name, folder in CLIPS.items():
        d = result["clips"][name] = run(args.root/folder/"sequence.json")
        print(name,d["tracking"],d["summary"],flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    main()
