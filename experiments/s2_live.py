"""Run sensor-only map feedback on the development transfer room. No office access."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_inputs import ROOMS,OUT,Sequence,write
from experiments.s2_fit import FOLDS,SEEDS,fit,training,data_for
from experiments.s1_hires_input import prepare
from experiments.s1_hires import Tiled,digest
from experiments.s2_geometry import compact,compare
from splatgain.cohort_stream import EditedStream
from splatgain.stream import SensorFrame,render_current


def fitted(folder):
    data = data_for(folder,FOLDS)
    reference = json.loads((OUT/"alignment.json").read_bytes())["clips"]
    for name,item in data.items():
        if digest(item["targets"])!=reference[name]["targets"]["consistent"]["hash"]:
            raise ValueError("training data changed")
    training_set = training(data,FOLDS,True)
    models = {}
    for k in ("mlp","coupled"):
        for s in SEEDS:
            model,trace = fit(k,s,training_set)
            models[f"{k}_{s}"] = model
    return models


def build(items,policy,backend,renderer,model=None,shadow=False,shared=False,guard="free",graph=None,encoder=None):
    cv2.setRNGSeed(2407)
    stream = EditedStream(policy,backend,model=model,shadow=shadow,shared=shared,guard=guard,graph=graph,
                          encoder=encoder)
    logs,snapshots,hashes = [],[],[]
    for i,f in enumerate(items,1):
        t = perf_counter()
        event = stream.push(f)
        if not event["committed"]:
            raise ValueError(f"tracking failure on {f.uid} requires a distinct missing-frame analysis")
        im,_,timing = render_current(stream.stream,f,renderer)
        elapsed = (perf_counter()-t)*1000
        if not np.isfinite(im).all():
            raise ValueError("invalid camera render")
        h = stream.field()
        hashes.append(digest(np.array(event["pose"]),h["ids"],h["center"],h["rgb"]))
        row = dict(uid=f.uid,status=event["status"],ms=elapsed,render_ms=timing["total_ms"],
                   support_ms=event["support_ms"],points=len(h["ids"]),frame_hash=digest(im))
        if i%3==0:
            row["edit"] = event["edit"]
            row["state"] = stream.stream.mapper.fingerprint
            snapshots.append(h)
        logs.append(row)
    return (dict(events=logs,centres=digest(np.array(hashes,dtype="S64")),
                 mean_ms=float(np.mean([r["ms"] for r in logs])),
                 p95_ms=float(np.percentile([r["ms"] for r in logs],95)),
                 decision_ms=float(np.mean([r["edit"]["decision_ms"] for r in logs if "edit" in r]))),
            snapshots)


def run(args):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    models = fitted(args.folder)
    path = args.work/ROOMS["meeting"]/"sequence.json"
    seq = Sequence(path,1)
    ref = json.loads((ROOT/"results/s1/transfer.json").read_bytes())
    if seq.sha!=ref["manifest"]:
        raise ValueError("different transfer room")
    items = []
    for f in seq.mapping():
        m,_ = prepare(f,np.zeros(3),1.)
        items.append(SensorFrame(m.uid,m.time,m.K,m.rgb,m.depth))
    if [digest(np.rint(m.rgb*255).astype(np.uint8),np.rint(m.depth*1000).astype(np.uint16),
               m.K) for m in items]!=ref["inputs"]:
        raise ValueError("sensor drift")
    del f,m
    low,full = Tiled("cuda",blur_var=.09/16),Tiled("cuda")
    jobs = {k:(k,None,False) for k in ("keep","wide","geometry")}
    for k,v in models.items():
        jobs[k] = ("network",v,False)
        if k.startswith("coupled_"):
            jobs["shadow_"+k] = ("network",v,True)
    log,fields = {},{}
    for k,(policy,model,shadow) in jobs.items():
        r,fields[k] = build(items,policy,low,full,model,shadow,args.shared)
        if model is not None:
            r["weights"] = sha256(b"".join(v.numpy().tobytes() for v in model.state_dict().values())).hexdigest()
        log[k] = r
        if r["centres"]!=log["keep"]["centres"]:
            raise ValueError("pose or association drift")
        print(k,round(r["mean_ms"],1),round(r["decision_ms"],1),flush=True)
    # Only after every arm has completed tracking, geometry and all physical edits.
    base = np.linalg.inv(np.asarray(seq.maps[0]["T_wc"]))
    queries = seq.scoring()
    for clock in ("arrival","final"):
        rows = {k:[] for k in fields}
        for j,q in enumerate(queries):
            if sum(f.time<q.time for f in items)!=3*j+3:
                raise ValueError("wrong holdout")
            T = base@q.pose
            T[:3,3] *= .256
            snapshots = {k:s[j if clock=="arrival" else -1] for k,s in fields.items()}
            for key,v in compare(snapshots,full,q,T).items():
                rows[key].append(v)
        for k in fields:
            log[k][clock] = compact(rows[k])
        print(clock,{k:v[clock]["counts"]["10"][1]-log["keep"][clock]["counts"]["10"][1]
                     for k,v in log.items()},flush=True)
    return dict(scope="Meeting-room transfer only. Causal edits computed on the current live map. Time excludes decoding.",
                torch=str(torch.__version__),numpy=np.__version__,cv2=cv2.__version__,manifest=seq.sha,
                inputs=ref["inputs"],shared=args.shared,arms=log)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--shared",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose fresh output")
    write(a.output,run(a))
