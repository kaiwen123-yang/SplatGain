"""Check frozen live maps against sensor, multi-view proxy and independent scan."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json
from hashlib import sha256
import sys
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s4_deadline import frames,digest,RGBDStream,Tiled,Frame
from experiments.s3_trace import sensor
from experiments.s6_decisions import S6,FOLDS,SEEDS,save_json,load,parameters
from splatgain.birth import regions,assignment,apply
from splatgain.footprint import radius
from splatgain.duration import advance,remember
from splatgain.consensus import consensus


def reconstruct(a,n,items):
    ctrl = ("primary","cap") if a.supplement else ("primary","duration","equal")
    logs = {k:json.loads((S6/k/(n+".json")).read_bytes())["arms"] for k in ctrl}
    paths = {"keep":("primary",None,"tier")}
    cases = (("fixed_middle2","cap","middle2"),("fixed_middle3","cap","middle3"),
             ("fixed_mlp_cap2","cap","cap2")) if a.supplement else (
             ("local_tier","primary","tier"),("fixed_tier","duration","tier"),
             ("fixed","equal","learned"),("fixed_cap2","duration","cap2"))
    for k,part,life in cases:
        for s in SEEDS:
            paths[f"{k}_{s}"] = (part,s,life)
    models = {s:load(a,n,s)["values"]["learned"] for s in SEEDS}
    stream = RGBDStream(stride=4,max_additions=3072)
    cv2.setRNGSeed(2407)
    memory = {k:[] for k in paths}
    states = {k:[] for k in paths}
    hashes = []
    start = 0
    for t,f in enumerate(items):
        row = stream.push(f)
        if not row["committed"]:
            raise ValueError("lost")
        T = np.asarray(row["pose"])
        base = stream.mapper._state()
        hashes.append(digest(T,base["ids"],base["center"],base["rgb"]))
        if t%3!=2:
            continue
        j = t//3
        K = f.K.copy()
        K[:2,2] -= 1
        K[:2] /= 4
        v = Frame(f.uid,f.time,K,T,f.rgb[1::4,1::4],f.depth[1::4,1::4])
        g = regions(base,start,v)
        r = radius(base,g)
        for key,(part,s,life) in paths.items():
            state = dict(base)
            if key!="keep":
                event = logs[part][key]["events"][j]
                if digest(g)!=event["cohort"]:
                    raise ValueError("cohort drift")
                for k in ("log_scale","opacity_logit","orientation"):
                    if j:
                        state[k] = np.concatenate((states[key][-1][k],base[k][start:]))
                state,memory[key],count,_ = advance(memory[key],j,state,base["counts"],v,life,models[s])
                if count!=event["retired"]:
                    raise ValueError("lifetime drift")
                code = assignment(g,np.array(list(map(int,event["actions"]))))
                old = remember(j,state,g,base["counts"],code,r)
                if old is not None:
                    memory[key].append(old)
                state = apply(state,code,T[:3,:3])
            if digest(*state.values())!=logs[part][key]["events"][j]["state"]:
                raise ValueError("state mismatch")
            states[key].append({k:state[k] for k in ("ids","center","rgb","log_scale","orientation","opacity_logit")})
        start = len(g)
    if digest(np.asarray(hashes,dtype="S64"))!=logs["primary"]["keep"]["centres"]:
        raise ValueError("unmatched trajectory")
    return states,{k:logs[p][k] for k,(p,_,_) in paths.items()}


def paired(before,z,truth):
    ref = truth.astype(float)
    return (abs(z-ref)<=.10).astype(np.int8)-(abs(before-ref)<=.10).astype(np.int8)


def compare(old,new,raw,multi,reference):
    valid = (raw>=.12)&(raw<=8)
    scan = reference>0
    common = valid&scan
    shared = common&(multi>0)
    agree = shared&(np.abs(raw.astype(float)-multi)<=.05)
    d = paired(old,new,reference)
    s = paired(old,new,raw)
    m = paired(old,new,multi)
    rows = []
    for zone in (common,shared,agree):
        rows.append([int(zone.sum()),int(d[zone].sum()),int(s[zone].sum()),
                     int(m[zone].sum()) if zone is not common else 0,
                     int(np.abs(d[zone]).sum()),int(np.abs((d-s)[zone]).sum()),
                     int(np.abs((d-m)[zone]).sum()) if zone is not common else 0,
                     int(d[scan&~valid].sum()),int(d[scan].sum())])
    return np.array(rows)


def run(a,n):
    seq,items,origin,factor = frames(n,a.work)
    states,logs = reconstruct(a,n,items)
    maps = []
    for f in seq.mapping():
        T = np.linalg.inv(origin)@f.pose
        T[:3,3] *= factor
        maps.append(replace(f,pose=T))
    backend = Tiled("cuda")
    out = {k:{t:np.zeros((3,9),np.int64) for t in ("arrival","final")} for k in states if k!="keep"}
    for i,(q,(uid,raw)) in enumerate(zip(seq.scoring(),sensor(n,seq),strict=True)):
        if uid!=q.uid or sum(f.time<q.time for f in items)!=3*i+3:
            raise ValueError("query drift")
        pose = np.linalg.inv(origin)@q.pose
        pose[:3,3] *= factor
        multi,_ = consensus(maps,replace(q,pose=pose))
        for clock in ("arrival","final"):
            for k,series in states.items():
                image = backend(series[i if clock=="arrival" else -1],q.K,pose,q.size)[0]
                z = np.where(image[...,5]>0,image[...,5],np.inf)
                if k=="keep":
                    before = z
                    continue
                v = compare(before,z,raw,multi,q.depth)
                expected = logs[k][clock]["per_view"][i][1]-logs["keep"][clock]["per_view"][i][1]
                if v[0,-1]!=expected:
                    raise ValueError("score drift")
                out[k][clock] += v
    sources = ("primary","cap") if a.supplement else ("primary","duration","equal")
    return dict(manifest=seq.sha,source={p:sha256((S6/p/(n+".json")).read_bytes()).hexdigest()
        for p in sources},zones=["sensor_scan","all_three","agree5cm"],
        order=["rays","scan","sensor","multi_if_present","absolute_scan","sensor_l1","multi_l1_if_present",
               "scan_only","scan_all"],arms={k:{t:v.tolist() for t,v in r.items()} for k,r in out.items()})


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    parameters(p)
    p.add_argument("--supplement",action="store_true")
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("names",nargs="+",choices=FOLDS)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for n in a.names:
        save_json(a.folder/(n+".json"),run(a,n))
        print(n,flush=True)
