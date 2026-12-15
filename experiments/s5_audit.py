"""Replay already sealed tracked edits and their expiry for the paired sensor audit."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import sys
import json
import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s4_deadline import frames,RGBDStream,Frame,digest,apply,regions,assignment,Tiled,FOLDS
from experiments.s3_trace import audit,ORDER,sensor
from experiments.s5_select import S5,save_json
from splatgain.footprint import radius


def restore(items,log):
    cv2.setRNGSeed(2407)
    stream = RGBDStream(stride=4,max_additions=3072)
    snapshots,locked = [],[]
    start,undo = 0,None
    if log["policy"]["lifetime"] not in ("always","age1"):
        raise ValueError("only permanent and single-batch actions supported")
    for i,f in enumerate(items):
        row = stream.push(f)
        if not row["committed"]:
            raise ValueError("lost frame")
        T = np.asarray(row["pose"])
        field = {k:t.numpy() for k,t in vars(stream.mapper.field).items()}
        locked.append(digest(T,field["ids"],field["center"],field["rgb"]))
        if i%3!=2:
            continue
        j = i//3
        K = f.K.copy()
        K[:2,2] -= 1.
        K[:2] /= 4.
        v = Frame(f.uid,f.time,K,T,f.rgb[1::4,1::4],f.depth[1::4,1::4])
        idx = regions(field,start,v)
        if digest(idx)!=log["cohorts"][j]:
            raise ValueError("different candidates")
        if undo is not None:
            pts,scale = undo
            if len(pts)!=log["retired"][j]:
                raise ValueError("lease mismatch")
            field["log_scale"] = field["log_scale"].copy()
            field["log_scale"][pts] = scale
        code = assignment(idx,np.array(list(map(int,log["actions"][j]))))
        if log["policy"]["lifetime"]=="age1":
            expire = code==6
            if log["policy"]["tiered"]:
                expire &= np.r_[radius(field,idx)>.025,False][idx]
            pts = np.flatnonzero(expire)
            undo = (pts,field["log_scale"][pts])
        field = apply(field,code,T[:3,:3])
        stream.mapper.field = replace(stream.mapper.field,**{k:torch.from_numpy(field[k])
                                for k in ("log_scale","opacity_logit","orientation")})
        if stream.mapper.fingerprint!=log["states"][j]:
            raise ValueError("different live state")
        snapshots.append(field)
        start = len(idx)
    if digest(np.array(locked,dtype="S64"))!=log["centres"]:
        raise ValueError("different pose or association")
    return snapshots


def run(n,work,backend):
    logs,refs = {},{}
    for group in ("timing","replicas","durable","bound","correction"):
        blob = (S5/group/(n+".json")).read_bytes()
        refs[group] = sha256(blob).hexdigest()
        arms = json.loads(blob)["arms"]
        if group=="timing":
            logs["keep"] = arms["keep"]
        for k,v in arms.items():
            if k.rsplit("_",1)[0] in ("base","attention","matched","correct","tier_base","tier_long",
                                      "tier_mlp","bounded_long"):
                logs[k] = v
    if len(logs)!=25:
        raise ValueError("missing arm")
    seq,items,origin,factor = frames(n,work)
    views = []
    for j,(q,(uid,raw)) in enumerate(zip(seq.scoring(),sensor(n,seq),strict=True)):
        if uid!=q.uid or sum(f.time<q.time for f in items)!=j*3+3:
            raise ValueError("query mismatch")
        pose = np.linalg.inv(origin)@q.pose
        pose[:3,3] *= factor
        views.append((q,raw,pose))
    old,out = {},{}
    for name,log in logs.items():
        maps = restore(items,log)
        scores = {}
        for stage in ("arrival","final"):
            totals = defaultdict(int)
            for i,(q,raw,pose) in enumerate(views):
                field = maps[i if stage=="arrival" else -1]
                im = backend(field,q.K,pose,q.size)[0]
                z = np.where(im[...,5]==0,np.inf,im[...,5])
                if name=="keep":
                    old[stage,i] = z
                    continue
                m = audit(old[stage,i],z,raw,q.depth)
                delta = log[stage]["per_view"][i][1]-logs["keep"][stage]["per_view"][i][1]
                if m["scan"][3]!=delta:
                    raise ValueError("different score")
                for k,v in m.items():
                    totals[k] += v
            scores[stage] = {k:v.tolist() for k,v in totals.items()}
        if name!="keep":
            out[name] = scores
    print(n,"checked",flush=True)
    return dict(source=refs,order=ORDER,arms=out)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("names",nargs="+",choices=FOLDS)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    backend = Tiled("cuda")
    for n in a.names:
        out = a.folder/(n+".json")
        if out.exists():
            raise FileExistsError(out)
        save_json(out,run(n,a.work,backend))
