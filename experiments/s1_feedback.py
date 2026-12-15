"""Shadow predictions on incoming map observations, before assimilating them."""
from pathlib import Path
import argparse
from dataclasses import replace
import json
import time

import numpy as np
import torch
from s1_footprint import ROOT, CLIPS, Sequence, SeedMap, poses, birth_flags, resized
from splatgain.decision import transitions


def probe(mapper, flags, incoming):
    if incoming.time <= mapper.last_time:
        raise ValueError("feedback must precede assimilation")
    def render(m):
        z = m.render(incoming).surface_depth.numpy()
        return np.where(z>0,z,np.inf)
    old = render(mapper)
    new = render(resized(mapper,flags))
    valid = (incoming.depth>=.12)&(incoming.depth<=8.)
    if not valid.any():
        return [0,0]
    table = transitions(old[valid],new[valid],incoming.depth[valid],.1)
    return [int(table[:,1].sum()-table[1,1]),int(table[1].sum()-table[1,1])]


def gates(feedback):
    window = np.array(feedback[-3:])
    g,h = window.sum(0)
    return {"keep":False,"always":True,"latest":bool(window[-1,0]>window[-1,1]),
            "recent":bool(g>h),"cautious":bool(g>2*h),
            "majority":bool((window[:,0]>window[:,1]).sum()>len(window)/2)}


def run(root, key, prior):
    seq = Sequence(root/CLIPS[key]/"sequence.json",16)
    frames = seq.mapping()
    if seq.sha!=prior["manifest"]:
        raise ValueError("manifest drift")
    frames = poses(frames,np.linalg.inv(frames[0].pose),prior["scale"])
    frames[0] = replace(frames[0],pose=np.eye(4))
    mapper = SeedMap()
    flags = np.zeros(0,bool)
    history,decisions,latency = [],[],[]
    for i,f in enumerate(frames):
        if i:
            start = time.perf_counter_ns()
            history.append(probe(mapper,flags,f))
            latency.append((time.perf_counter_ns()-start)/1e6)
        log = mapper.update(f)
        born = mapper.field.center[len(flags):].numpy()
        flags = np.r_[flags,birth_flags(f,born)]
        if len(flags)!=log["points"]:
            raise ValueError("birth mismatch")
        if (i+1)%3==0:
            decisions.append((mapper.fingerprint,gates(history)))
    # Only here do we score decisions with the held-out transitions.
    totals,events = {},[]
    for (state,chosen),record in zip(decisions,prior["views"],strict=True):
        if state!=record["state"]:
            raise ValueError("different candidate map")
        by_cm = {}
        for tol in ("10","5"):
            t = np.array(record["transitions"][tol]["edge"])
            g,h = int(t[:,1].sum()-t[1,1]),int(t[1].sum()-t[1,1])
            by_cm[tol] = [g,h]
            for name,accept in dict(chosen,oracle=g>h).items():
                v = totals.setdefault(tol,{}).setdefault(name,dict(uses=0,gain=0,harm=0,net=0))
                if accept:
                    v["uses"]+=1
                    v["gain"]+=g
                    v["harm"]+=h
                    v["net"]+=g-h
        events.append(dict(query=record["uid"],choice=chosen,held_out=by_cm))
    return dict(feedback=history,events=events,summary=totals,
                probe_ms=np.percentile(latency,[50,95]).tolist())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh path")
    torch.set_num_threads(1)
    data = json.loads((ROOT/"results/s1/footprint.json").read_text(encoding="utf8"))
    out = dict(scope="Exploratory feedback for reversible readout. Oracle uses held-out labels only after selection.",
               feedback="pre-write 10cm gain and harm, map frames 2 onward",clips={})
    for name in CLIPS:
        v = out["clips"][name] = run(args.root,name,data["clips"][name])
        print(name,v["summary"]["10"],v["probe_ms"],flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(out,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
