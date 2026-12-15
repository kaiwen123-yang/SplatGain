"""Matched runtime, weights and sensor data. Factor camera path and policy feedback."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s3_live import (fit_room,compare,compact,OUT,Sequence,ROOMS,prepare,
                                 SensorFrame,Tiled,digest)
from splatgain.cohort_stream import EditedStream
from splatgain.real.sequence import Frame
from splatgain.stream import RGBDStream
from splatgain.seedmap import SeedMap


class PathReplay:
    """Decision stream receives a frozen trajectory, in first-camera coordinates."""
    def __init__(self,poses):
        self.poses = iter(poses)
        self.mapper = SeedMap(max_additions=3072)

    def push(self,f):
        pose = next(self.poses)
        K = f.K.copy()
        K[:2,2] -= 1
        K[:2] /= 4
        self.mapper.update(Frame(f.uid,f.time,K,pose,f.rgb[1::4,1::4],f.depth[1::4,1::4]))
        return dict(committed=True,pose=pose.tolist())


def replay(frames,poses,net,shadow,backend):
    stream = EditedStream("network" if net is not None else "keep",backend,model=net,
                          shadow=shadow,guard="switch" if net is not None else "free",shared=True)
    stream.stream = PathReplay(poses)
    logs,maps = [],[]
    for f in frames:
        row = stream.push(f)
        if "edit" in row:
            d = row["edit"]
            h = stream.field()
            logs.append(dict(actions=d["actions"],cohort=d["cohort"],balance=d.get("balance"),
                             state=stream.stream.mapper.fingerprint,points=len(h["ids"])))
            maps.append(h)
    return maps,logs


def check(name,a):
    cv2.setRNGSeed(2407)
    models,train = fit_room(a.proxy,name)
    control = json.loads((ROOT/"results/s3/live"/(name+".json")).read_bytes())
    rec = json.loads((OUT/"maps.json").read_bytes())["clips"][name]
    seq = Sequence(a.work/ROOMS[name]/"sequence.json",1)
    if not seq.sha==rec["manifest"]==control["manifest"]:
        raise ValueError("manifest mismatch")
    origin = np.asarray(seq.maps[0]["T_wc"])
    base = np.linalg.inv(origin)
    tracker = RGBDStream(stride=4,max_additions=3072)
    paths = dict(given=[],tracked=[])
    items = []
    for f,h in zip(seq.mapping(),control["inputs"],strict=True):
        m,code = prepare(f,origin[:3,3],rec["factor"])
        if h!=code:
            raise ValueError("map mismatch")
        s = SensorFrame(m.uid,m.time,m.K,m.rgb,m.depth)
        items.append(s)
        paths["given"].append(base@m.pose)
        t = tracker.push(s)
        if not t["committed"]:
            raise ValueError("lost frame")
        paths["tracked"].append(np.asarray(t["pose"]))
    low = Tiled("cuda",blur_var=.09/16)
    full = Tiled("cuda")
    result = dict(train=train,manifest=seq.sha,paths={})
    for family,poses in paths.items():
        all_maps,logs = {},{}
        jobs = {"keep":(None,False)}
        for k,m in models.items():
            if "mean" in k:
                continue
            expected = control["arms"]["switch_"+k]["weights"]
            if expected!=sha256(b"".join(v.numpy().tobytes() for v in m.state_dict().values())).hexdigest():
                raise ValueError("weight mismatch")
            for mode in ("shadow","live"):
                jobs[mode+"_"+k] = (m,mode=="shadow")
        for label,(net,shadow) in jobs.items():
            states,events = replay(items,poses,net,shadow,low)
            all_maps[label] = states
            logs[label] = dict(events=events)
            if [e["cohort"] for e in events]!=[e["cohort"] for e in logs["keep"]["events"]]:
                raise ValueError("cohort drift")
            if family=="tracked" and not shadow:
                ref = control["arms"][label.replace("live_","switch_")]
                if [e["state"] for e in events]!=[e["state"] for e in ref["events"] if "edit" in e]:
                    raise ValueError("different live stream")
        queries = seq.scoring()
        rows = {k:[] for k in logs}
        for i,q in enumerate(queries):
            if sum(f.time<q.time for f in items)!=3*i+3:
                raise ValueError("query drift")
            pose = base@q.pose
            pose[:3,3] *= rec["factor"]
            branch = {k:m[i] for k,m in all_maps.items()}
            for k,v in compare(branch,full,q,pose).items():
                rows[k].append(v)
        for k in logs:
            scores = compact(rows[k])
            logs[k]["counts"] = scores["counts"]
            logs[k]["per_view"] = scores["per_view"]
            if family=="tracked" and not k.startswith("shadow"):
                ref = control["arms"][k.replace("live_","switch_")]["arrival"]
                if scores["counts"]!=ref["counts"]:
                    raise ValueError("different scoring")
        result["paths"][family] = dict(trajectory=digest(np.array(poses)),arms=logs)
        print(name,family,flush=True)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--proxy",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    data = {n:check(n,a) for n in ("bonn","vista_new")}
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(dict(clips=data),f,separators=(",",":"),allow_nan=False)
        f.write("\n")
