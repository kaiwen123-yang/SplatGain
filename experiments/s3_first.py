"""Open only the first blocked expansion gate. Freeze or recompute future edits."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s3_bridge import (PathReplay,EditedStream,RGBDStream,Sequence,ROOMS,SensorFrame,
                                  prepare,fit_room,Tiled,compare,compact,digest,OUT)
from splatgain.birth import apply,assignment,regions
from splatgain.real.sequence import Frame


def release(field,idx,d,axis):
    """Restore only suppressed expansion. All remaining edits were already applied."""
    a = d["actions"]
    b = d["proposed"]
    if d["balance"]>0 or a!=b.replace("6","0"):
        raise ValueError("expected a closed gate")
    cmd = assignment(idx,np.array([6 if z=="6" else 0 for z in b]))
    return apply(field,cmd,axis)


def branch(items,poses,net,low,base,original):
    stream = EditedStream("network",low,model=net,shared=True,guard="switch")
    stream.stream = PathReplay(poses)
    frozen,live,edited = [],[],[]
    events = [r for r in original["events"] if "edit" in r]
    start = 0
    for i,(f,T) in enumerate(zip(items,poses,strict=True)):
        r = stream.push(f)
        if "edit" not in r:
            continue
        j = len(live)
        d = r["edit"]
        raw = base[j]
        n = len(raw["ids"])
        K = f.K.copy()
        K[:2,2] -= 1.
        K[:2] /= 4
        view = Frame(f.uid,f.time,K,T,f.rgb[1::4,1::4],f.depth[1::4,1::4])
        idx = regions(raw,start,view)
        old = events[j]["edit"]
        if digest(idx)!=d["cohort"] or old["cohort"]!=d["cohort"]:
            raise ValueError("different IDs")
        if j==0:
            if d["proposed"]!=old["proposed"] or stream.stream.mapper.fingerprint!=events[j]["state"]:
                raise ValueError("different first proposal")
            opened = release(stream.field(),idx,d,T[:3,:3])
            mapper = stream.stream.mapper
            mapper.field = replace(mapper.field,log_scale=torch.from_numpy(opened["log_scale"]))
            initial = opened
            fields = initial
        else:
            # Transport birth-only shape edits to the updated common centres.
            # Fixed IDs never change order. Later cohorts use the original live actions.
            code = assignment(idx,np.array(list(map(int,old["actions"]))))
            fields = apply(raw,code,T[:3,:3])
            for key in ("log_scale","orientation","opacity_logit"):
                fields[key] = np.concatenate((frozen[-1][key],fields[key][start:]))
        now = stream.field()
        for key in ("ids","center","rgb"):
            np.testing.assert_array_equal(now[key],fields[key])
        live.append(now)
        frozen.append(fields)
        edited.append(dict(actions=d["proposed"] if j==0 else d["actions"],balance=d["balance"],
                           changed=sum(x!=y for x,y in zip(d["proposed"] if j==0 else d["actions"],
                                                         old["actions"],strict=True))))
        start = n
    return live,frozen,edited


def run(n,a):
    cv2.setRNGSeed(2407)
    seq = Sequence(a.work/ROOMS[n]/"sequence.json",1)
    prior = json.loads((ROOT/f"results/s3/live/{n}.json").read_bytes())
    rec = json.loads((OUT/"maps.json").read_bytes())["clips"][n]
    if seq.sha!=prior["manifest"]:
        raise ValueError("wrong input")
    nets,_ = fit_room(a.proxy,n)
    tracker = RGBDStream(stride=4,max_additions=3072)
    items,poses,base = [],[],[]
    origin = np.asarray(seq.maps[0]["T_wc"])
    for f,h in zip(seq.mapping(),prior["inputs"],strict=True):
        m,code = prepare(f,origin[:3,3],rec["factor"])
        if code!=h:
            raise ValueError("input drift")
        item = SensorFrame(m.uid,m.time,m.K,m.rgb,m.depth)
        items.append(item)
        poses.append(np.array(tracker.push(item)["pose"]))
        if len(items)%3==0:
            base.append({k:v.numpy() for k,v in vars(tracker.mapper.field).items()})
    low,full = Tiled("cuda",blur_var=.09/16),Tiled("cuda")
    branches,logs = {"keep":base},{}
    for key,net in nets.items():
        if "mean" in key:
            continue
        ref = prior["arms"]["switch_"+key]
        if ref["weights"]!=sha256(b"".join(v.numpy().tobytes() for v in net.state_dict().values())).hexdigest():
            raise ValueError("model drift")
        live,frozen,events = branch(items,poses,net,low,base,ref)
        branches["live_"+key],branches["fixed_"+key] = live,frozen
        logs[key] = events
    rows = {k:[] for k in branches}
    for i,q in enumerate(seq.scoring()):
        if sum(f.time<q.time for f in items)!=3*i+3:
            raise ValueError("chronology")
        pose = np.linalg.inv(origin)@q.pose
        pose[:3,3] *= rec["factor"]
        arms = {k:v[i] for k,v in branches.items()}
        for k,row in compare(arms,full,q,pose).items():
            rows[k].append(row)
    out = {}
    for k,v in rows.items():
        scores = compact(v)
        out[k] = dict(counts=scores["counts"],per_view=scores["per_view"])
    if out["keep"]["per_view"]!=prior["arms"]["keep"]["arrival"]["per_view"]:
        raise ValueError("different keep stream")
    print(n,flush=True)
    return dict(manifest=seq.sha,decisions=logs,arms=out)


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
    clips = {n:run(n,a) for n in ("bonn","vista_new")}
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(dict(clips=clips),f,separators=(",",":"),allow_nan=False)
        f.write("\n")
