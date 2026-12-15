"""RGB-D only with re-estimated poses, live edits and pre/post gate. Local small fits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_live import (build,compact,compare,prepare,SensorFrame,Tiled,digest,
                                 Sequence,ROOMS,FOLDS,SEEDS,OUT,data_for,training)
from experiments.s3_fit import fit,DESIGNS


def fit_room(folder,n):
    train = [k for k in FOLDS if k!=n]
    data = data_for(folder,train)
    check = json.loads((OUT/"alignment.json").read_bytes())["clips"]
    for k,v in data.items():
        if digest(v["targets"])!=check[k]["targets"]["consistent"]["hash"]:
            raise ValueError("different training labels")
    samples = training(data,train,True)
    models = {}
    for arch in ("coupled","mlp","coupled_mean","mlp_mean"):
        for s in SEEDS:
            models[f"{arch}_{s}"] = fit(DESIGNS[arch],samples,s)[0]
    return models,train


def simulate(seq,items,models,low,full,committee=False):
    paths = {"keep":("keep",None,"free"),"wide":("wide",None,"free"),
             "geometry":("geometry",None,"free"),"backup_wide":("wide",None,"backup")}
    for k,model in models.items():
        if "mean" not in k:
            paths[k] = ("network",model,"free")
        paths["switch_"+k] = ("network",model,"switch")
    if committee:
        from splatgain.committee import Committee
        paths = {"keep":paths["keep"]}
        for arch in ("coupled","mlp","coupled_mean","mlp_mean"):
            group = [models[f"{arch}_{s}"] for s in SEEDS]
            for mode in ("average","unanimous"):
                paths[mode+"_"+arch] = ("network",Committee(group,mode).eval(),"switch")
    logs,maps = {},{}
    for key,(policy,net,guard) in paths.items():
        row,states = build(items,policy,low,full,net,shared=True,guard=guard)
        if net is not None:
            row["weights"] = sha256(b"".join(v.numpy().tobytes() for v in net.state_dict().values())).hexdigest()
        logs[key],maps[key] = row,states
        if row["centres"]!=logs["keep"]["centres"]:
            raise ValueError("tracker or association drift")
        for a,b in zip(logs["keep"]["events"],row["events"],strict=True):
            if "edit" in a and a["edit"]["cohort"]!=b["edit"]["cohort"]:
                raise ValueError("candidate drift")
        print(seq.name,key,round(row["mean_ms"],1),flush=True)
    return logs,maps


def execute(a):
    n = a.name
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    models,train = fit_room(a.proxy,n)
    seq = Sequence(a.work/ROOMS[n]/"sequence.json",1)
    rec = json.loads((OUT/"maps.json").read_bytes())["clips"][n]
    if rec["manifest"]!=seq.sha:
        raise ValueError("different sensor sequence")
    frames = []
    for f,h in zip(seq.mapping(),rec["inputs"],strict=True):
        m,code = prepare(f,np.array(seq.maps[0]["T_wc"])[:3,3],rec["factor"])
        if code!=h:
            raise ValueError("sensor mismatch")
        frames.append(SensorFrame(m.uid,m.time,m.K,m.rgb,m.depth))
    # Model, tracker and edits only see the five fields of SensorFrame.
    logs,maps = simulate(seq,frames,models,Tiled("cuda",blur_var=.09/16),Tiled("cuda"),a.committee)
    if a.committee:
        control = json.loads((ROOT/"results/s3/live"/(n+".json")).read_bytes())["arms"]
        if logs["keep"]["centres"]!=control["keep"]["centres"]:
            raise ValueError("different stream")
        for key,m in models.items():
            h = sha256(b"".join(v.numpy().tobytes() for v in m.state_dict().values())).hexdigest()
            if h!=control["switch_"+key]["weights"]:
                raise ValueError("different refit")
    base = np.linalg.inv(np.asarray(seq.maps[0]["T_wc"]))
    queries = seq.scoring()
    full = Tiled("cuda")
    for clock in ("arrival","final"):
        rows = {k:[] for k in logs}
        for i,q in enumerate(queries):
            if sum(f.time<q.time for f in frames)!=3*i+3:
                raise ValueError("query time mismatch")
            pose = base@q.pose
            pose[:3,3] *= rec["factor"]
            snapshots = {k:v[i if clock=="arrival" else -1] for k,v in maps.items()}
            for k,v in compare(snapshots,full,q,pose).items():
                rows[k].append(v)
        for k in logs:
            logs[k][clock] = compact(rows[k])
        print(n,clock,"finished",flush=True)
    return dict(name=n,manifest=seq.sha,inputs=rec["inputs"],fit_rooms=train,torch=str(torch.__version__),
                cv2=cv2.__version__,numpy=np.__version__,arms=logs)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=[*FOLDS,"meeting"])
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--proxy",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--committee",action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    data = execute(a)
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
