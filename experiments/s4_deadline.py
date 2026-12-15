"""Reconstruct every completed frame, including the two between decisions, for FIFO scoring."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import json
from hashlib import sha256
import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s4_live import (FOLDS,ROOMS,OUT,Sequence,Tiled,PERIODS,prepare,SensorFrame,deadlines)
from splatgain.birth import apply,assignment,regions
from splatgain.stream import RGBDStream
from splatgain.real.sequence import Frame,digest
from splatgain.decision import _states


def latest(elapsed,period):
    if period<=0 or len(elapsed)%3 or not len(elapsed) or min(elapsed)<0 or not np.isfinite(elapsed).all():
        raise ValueError("invalid releases")
    finish,completed = 0.,[]
    for i,ms in enumerate(elapsed):
        finish = max(finish,period*i)+ms
        completed.append(finish)
    releases = [int(np.searchsorted(completed[:i],period*i,side="right"))-1
                for i in range(3,len(elapsed)+1,3)]
    if [(r+1)//3-1 for r in releases]!=deadlines(elapsed,period):
        raise ValueError("inconsistent batch readiness")
    return releases


def frames(n,work):
    seq = Sequence(work/ROOMS[n]/"sequence.json",1)
    rec = json.loads((OUT/"maps.json").read_bytes())["clips"][n]
    if seq.sha!=rec["manifest"]:
        raise ValueError("changed sensor manifest")
    origin = np.asarray(seq.maps[0]["T_wc"])
    items = []
    for f,h in zip(seq.mapping(),rec["inputs"],strict=True):
        m,code = prepare(f,origin[:3,3],rec["factor"])
        if h!=code:
            raise ValueError("different sensor data")
        items.append(SensorFrame(m.uid,m.time,m.K,m.rgb,m.depth))
    return seq,items,origin,rec["factor"]


def restore(items,log):
    cv2.setRNGSeed(2407)
    stream = RGBDStream(stride=4,max_additions=3072)
    start,views,hashes = 0,[],[]
    for j,f in enumerate(items):
        e = stream.push(f)
        if not e["committed"]:
            raise ValueError("tracking failure")
        field = {k:t.numpy() for k,t in vars(stream.mapper.field).items()}
        T = np.asarray(e["pose"])
        if j%3==2:
            K = f.K.copy()
            K[:2,2] -= 1
            K[:2] /= 4
            view = Frame(f.uid,f.time,K,T,f.rgb[1::4,1::4],f.depth[1::4,1::4])
            idx = regions(field,start,view)
            code = assignment(idx,np.array(list(map(int,log["actions"][j//3]))))
            field = apply(field,code,T[:3,:3])
            stream.mapper.field = replace(stream.mapper.field,**{k:torch.from_numpy(field[k])
                for k in ("log_scale","orientation","opacity_logit")})
            if stream.mapper.fingerprint!=log["states"][j//3]:
                raise ValueError(("replay state mismatch",j))
            start = len(idx)
        hashes.append(digest(T,field["ids"],field["center"],field["rgb"]))
        views.append(field)
    if digest(np.array(hashes,dtype="S64"))!=log["centres"]:
        raise ValueError("trajectory mismatch")
    return views


def evaluate(latencies,arm,views,queries,origin,factor,renderer):
    memo = {}
    def read(i,r):
        if r<0:
            return [0,0]
        if r==3*i+2:
            return arm["arrival"]["per_view"][i][1:3]
        if (i,r) not in memo:
            q = queries[i]
            pose = np.linalg.inv(origin)@q.pose
            pose[:3,3] *= factor
            z = renderer(views[r],q.K,pose,q.size)[0][...,5]
            mask = q.depth>0
            z = np.where(z[mask]>0,z[mask],np.inf)
            memo[i,r] = [int(np.count_nonzero(_states(z,q.depth[mask].astype(float),t)==1))
                         for t in (.10,.05)]
        return memo[i,r]
    out = []
    for trial in latencies:
        scores = {}
        for p in PERIODS:
            idx = latest(trial["elapsed"],p)
            rows = [read(i,r) for i,r in enumerate(idx)]
            scores[str(p)] = dict(latest=idx,per_view=rows,correct=np.sum(rows,0).tolist())
        out.append(scores)
    return out


def run(n,a,renderer):
    raw = (a.source/(n+".json")).read_bytes()
    bundle = json.loads(raw)
    seq,items,origin,factor = frames(n,a.work)
    if bundle["manifest"]!=seq.sha:
        raise ValueError("manifest drift")
    queries = seq.scoring()
    if any(sum(f.time<q.time for f in items)!=3*i+3 for i,q in enumerate(queries)):
        raise ValueError("unexpected query")
    arms = {}
    for k in bundle["timing"]:
        log = bundle["arms"][k]
        views = restore(items,log)
        arms[k] = evaluate(bundle["timing"][k],log,views,queries,origin,factor,renderer)
    print(n,flush=True)
    return dict(source=sha256(raw).hexdigest(),arms=arms)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    full = Tiled("cuda")
    result = {n:run(n,a,full) for n in (*FOLDS,"meeting")}
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(dict(clips=result),f,allow_nan=False,separators=(",",":"))
        f.write("\n")
