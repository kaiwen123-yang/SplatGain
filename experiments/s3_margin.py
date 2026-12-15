"""Test a first-batch-only sensitivity margin against complete runs and frozen interventions."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s3_live import (OUT,ROOMS,FOLDS,fit_room,Sequence,SensorFrame,prepare,Tiled,
                                 build,compare,compact)


def run(n,a):
    seq = Sequence(a.work/ROOMS[n]/"sequence.json",1)
    main = json.loads((ROOT/f"results/s3/live/{n}.json").read_bytes())
    frozen = json.loads((ROOT/"results/s3/first.json").read_bytes())["clips"]
    rec = json.loads((OUT/"maps.json").read_bytes())["clips"][n]
    if not main["manifest"]==rec["manifest"]==seq.sha:
        raise ValueError("manifest mismatch")
    origin = np.array(seq.maps[0]["T_wc"])
    frames = []
    for f,h in zip(seq.mapping(),main["inputs"],strict=True):
        m,code = prepare(f,origin[:3,3],rec["factor"])
        if code!=h:
            raise ValueError("input drift")
        frames.append(SensorFrame(m.uid,m.time,m.K,m.rgb,m.depth))
    low = Tiled("cuda",blur_var=.09/16)
    full = Tiled("cuda")
    models,_ = fit_room(a.proxy,n)
    arms = {"keep":None,**{k:v for k,v in models.items() if "mean" not in k}}
    states,logs = {},{}
    for k,net in arms.items():
        ref = main["arms"]["switch_"+k if net else "keep"]
        if net and ref["weights"]!=sha256(b"".join(v.numpy().tobytes() for v in net.state_dict().values())).hexdigest():
            raise ValueError("different model")
        row,maps = build(frames,"network" if net else "keep",low,full,net,
                         shared=True,guard="margin" if net else "free")
        if row["centres"]!=ref["centres"]:
            raise ValueError("trajectory mismatch")
        decisions = [e for e in row["events"] if "edit" in e]
        ctrl = [e for e in ref["events"] if "edit" in e]
        if any(r["edit"]["cohort"]!=s["edit"]["cohort"] for r,s in zip(decisions,ctrl,strict=True)):
            raise ValueError("changed membership")
        first = decisions[0]["edit"]
        changed = bool(net and first["actions"]!=ctrl[0]["edit"]["actions"])
        if not changed and [e["state"] for e in decisions]!=[e["state"] for e in ctrl]:
            raise ValueError("unexpected change after identical initial decision")
        states[k] = maps
        logs[k] = dict(first=first,changed=changed,states=[e["state"] for e in decisions])
    queries = seq.scoring()
    for clock in ("arrival","final"):
        rows = {k:[] for k in arms}
        for i,q in enumerate(queries):
            if sum(m.time<q.time for m in frames)!=3*i+3:
                raise ValueError("time mismatch")
            pose = np.linalg.inv(origin)@q.pose
            pose[:3,3] *= rec["factor"]
            snapshots = {k:fields[i if clock=="arrival" else -1] for k,fields in states.items()}
            for k,row in compare(snapshots,full,q,pose).items():
                rows[k].append(row)
        for k,v in rows.items():
            r = compact(v)
            if logs[k]["changed"]:
                if clock=="arrival" and r["per_view"]!=frozen[n]["arms"]["live_"+k]["per_view"]:
                    raise ValueError("different first intervention")
            elif main["arms"]["switch_"+k if k!="keep" else "keep"][clock]["per_view"]!=r["per_view"]:
                raise ValueError("expected unchanged outcome")
            logs[k][clock] = dict(counts=r["counts"],per_view=r["per_view"],psnr_db=r["psnr_db"])
    test = logs["coupled_11"]["first"]
    print(n,test["balance"],test["mass"],test["allowed"],flush=True)
    return dict(manifest=seq.sha,margin=.05,arms=logs)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=(*FOLDS,"meeting"))
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--proxy",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    result = run(a.name,a)
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
