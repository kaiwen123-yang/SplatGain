"""TUM development mapping on sparse keyframes. Not the GOFusion Table I protocol.

Hold out each 40th paired view from both tracking and mapping. Replay keyframes
0,8,16,... from supplied or independently tracked poses. Render the previous
prefix and final map from first-frame-relative reference query poses.
"""
import argparse
from copy import copy
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from splatgain.stream import read_frames
from splatgain.seedmap import SeedMap
from splatgain.real.sequence import Frame
from splatgain.v3.tum import pairs, poses, role
from experiments.s7_views import measures
from experiments.s8_joint import low, setup, Tiled
from experiments.s9_report import read, save


def verify_track(packets, trace):
    expected = [(i,t,d) for i,(t,d,_) in enumerate(packets) if role(i,40)=="sensor"]
    actual = [(int(r["index"]),float(r["rgb_time"]),float(r["depth_time"])) for r in trace]
    if actual!=expected:
        raise ValueError("need the same TUM sequence without every 40th view")
    return {int(r["index"]):np.array(json.loads(r["T_wc"])) for r in trace if r["T_wc"]}


def run(root, mode, track):
    packets, _ = pairs(root)
    predicted = verify_track(packets,read(track)) if mode=="tracked" else {}
    if mode=="supplied":
        truth = poses(root,[t for t,_,_ in packets])
        origin = truth[packets[0][0]]
    elif 0 not in predicted:
        raise ValueError("missing first track")
    model = SeedMap(max_additions=3072)
    frames, queries = [], []
    for i,(t,d,line) in enumerate(packets):
        if role(i,40)=="query":
            queries.append((i,copy(model)))
            continue
        if i%8:
            continue
        pose = (np.linalg.solve(origin,truth[t]) if t in truth else None) if mode=="supplied" else predicted.get(i)
        event = dict(mode=mode,index=i,rgb_time=t,integrated=int(pose is not None),
                     matched="",added="",points=len(model.counts))
        if pose is not None:
            f = next(read_frames([line],root))
            update = model.update(low(f,pose))
            for key in ("matched","added","points"):
                event[key] = update[key]
        frames.append(event)
    # Only now sample query RGB-D. Ground truth is never passed to the tracker.
    truth = poses(root,[t for t,_,_ in packets])
    origin = truth[packets[0][0]]
    print(root.name,mode,"sealed",len(model.counts),flush=True)
    engine = Tiled("cpu")
    scores = []
    for i,partial in queries:
        t,d,line = packets[i]
        if t not in truth:
            raise ValueError("query pose unavailable")
        q = next(read_frames([line],root))
        pose = np.linalg.solve(origin,truth[t])
        view = Frame(q.uid,t,q.K,pose,q.rgb,q.depth)
        for clock,m in (("arrival",partial),("final",model)):
            field = {k:v.numpy() for k,v in vars(m.field).items()}
            img = engine(field,view.K,pose,view.size)[0]
            z = np.where(img[...,5]>0,img[...,5],np.inf)
            stats,_ = measures(z,img[...,:3],view)
            hit = np.isfinite(z)&(view.depth>0)
            scores.append(dict(mode=mode,index=i,clock=clock,rgb_time=t,last_map_time=m.last_time,
                          points=len(m.counts),hit=int(hit.sum()),
                          abs_depth_m=float(np.abs(z[hit]-view.depth[hit]).astype(float).sum()),
                          **{k:v for k,v in stats.items() if not k.startswith("obj_")}))
        print(mode,i,flush=True)
    return frames,scores


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--mode",choices=("tracked","supplied"),required=True)
    p.add_argument("--track",type=Path)
    p.add_argument("--folder",type=Path,required=True)
    a = p.parse_args()
    if (a.mode=="tracked") != (a.track is not None):
        p.error("provide --track only for tracked")
    setup()
    a.folder.mkdir(parents=True,exist_ok=False)
    frames,scores = run(a.root,a.mode,a.track)
    save(a.folder/"frames.csv",frames)
    save(a.folder/"scores.csv",scores)
