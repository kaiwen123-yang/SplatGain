"""Audit frozen live decisions with held raw depths and references. Never for training."""
import argparse
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
import torch
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s4_deadline import frames,restore,Tiled,FOLDS
from experiments.s3_trace import audit,sensor,ORDER


def evaluate(n,work,backend):
    logs,hashes = {},{}
    for folder in ("timing","replicas","split","direct","periodic"):
        blob = (ROOT/f"results/s4/{folder}/{n}.json").read_bytes()
        arm = json.loads(blob)["arms"]
        hashes[folder] = sha256(blob).hexdigest()
        if folder=="timing":
            logs["keep"] = arm["keep"]
        for k,v in arm.items():
            if folder in ("timing","replicas","split") and k.startswith(("mlp_mean_","physical_")):
                logs[k] = v
            if folder=="direct" and k=="time_11":
                logs[k] = v
            if folder=="periodic" and k=="periodic_time_11":
                logs[k] = v
    if len(logs)!=12:
        raise ValueError("missing arm")
    seq,items,origin,factor = frames(n,work)
    queries = seq.scoring()
    sensors = list(sensor(n,seq))
    base,stats = [],{}
    for k,entry in logs.items():
        maps = restore(items,entry)
        totals = defaultdict(int)
        for i,(q,(uid,raw)) in enumerate(zip(queries,sensors,strict=True)):
            if q.uid!=uid or sum(f.time<q.time for f in items)!=3*i+3:
                raise ValueError("time drift")
            pose = np.linalg.inv(origin)@q.pose
            pose[:3,3] *= factor
            im = backend(maps[3*i+2],q.K,pose,q.size)[0]
            z = np.where(im[...,5]==0,np.inf,im[...,5])
            if k=="keep":
                base.append(z)
                continue
            r = audit(base[i],z,raw,q.depth)
            expected = entry["arrival"]["per_view"][i][1]-logs["keep"]["arrival"]["per_view"][i][1]
            if r["scan"][3]!=expected:
                raise ValueError("different score")
            for label,v in r.items():
                totals[label] += v
        if k!="keep":
            stats[k] = {label:v.tolist() for label,v in totals.items()}
    print(n,"paired",flush=True)
    return dict(order=ORDER,source=hashes,arms=stats)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("names",nargs="+",choices=FOLDS)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    full = Tiled("cuda")
    for n in a.names:
        dest = a.folder/(n+".json")
        if dest.exists():
            p.error("fresh output required")
        result = evaluate(n,a.work,full)
        with dest.open("x",encoding="utf8",newline="") as f:
            json.dump(result,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
