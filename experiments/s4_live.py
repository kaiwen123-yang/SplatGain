"""Track, decide and edit the live RGB-D map. Timing and replica runs are separate."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import cv2
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s3_live import (build,compact,compare,prepare,SensorFrame,Tiled,Sequence,
                                 ROOMS,FOLDS,OUT,training,data_for)
from experiments.s3_fit import fit as previous_fit,DESIGNS as S3
from experiments.s4_fit import training_set,fit,state
from splatgain.occlusion import Occlusion

MODELS = ("mlp_mean","local","physical","pool_log","query_log")
PERIODS = (100,150)


class Readout(nn.Module):
    def __init__(self,model,route=None):
        super().__init__()
        self.model = model
        self.route = route

    def forward(self,x,c,*args):
        rates = self.model(x,c,*args,route=self.route)
        return torch.stack((rates[...,:3].sum(-1),rates[...,3:].sum(-1)),-1)


def deadlines(elapsed,period):
    """FIFO releases, including the duration of a render after each input."""
    if period<=0 or len(elapsed)%3 or not np.isfinite(elapsed).all() or min(elapsed)<0:
        raise ValueError("invalid timing")
    finish = 0.
    batches = []
    for i,ms in enumerate(elapsed):
        finish = max(finish,period*i)+ms
        if i%3==2:
            batches.append(finish)
    return [int(np.searchsorted(batches[:i+1],(i+1)*3*period,side="right"))-1
            for i in range(len(batches))]


def evaluate(seq,rec,frames,maps,logs,timing,full):
    queries = seq.scoring()
    base = np.linalg.inv(np.asarray(seq.maps[0]["T_wc"]))
    for clock in ("arrival","final"):
        rows = {k:[] for k in maps}
        for i,q in enumerate(queries):
            if sum(m.time<q.time for m in frames)!=3*i+3:
                raise ValueError("query timing")
            pose = base@q.pose
            pose[:3,3] *= rec["factor"]
            snapshots = {k:v[i if clock=="arrival" else -1] for k,v in maps.items()}
            for k,v in compare(snapshots,full,q,pose).items():
                rows[k].append(v)
        for k,v in rows.items():
            scores = compact(v)
            logs[k][clock] = {t:scores[t] for t in ("counts","psnr_db","per_view","paired")}
    if not timing:
        return
    for k,measurements in timing.items():
        cache = {}
        for trial in measurements:
            for p in PERIODS:
                ready = deadlines(trial["elapsed"],p)
                values = []
                for i,(j,q) in enumerate(zip(ready,queries,strict=True)):
                    if j<0:
                        val = [0,0]
                    elif i==j:
                        val = logs[k]["arrival"]["per_view"][i][1:3]
                    elif (i,j) in cache:
                        val = cache[i,j]
                    else:
                        pose = base@q.pose
                        pose[:3,3] *= rec["factor"]
                        z = full(maps[k][j],q.K,pose,q.size)[0][...,5]
                        truth = q.depth.astype(float)
                        val = [int(((truth>0)&(z>0)&(z>=truth-tol)&(z<=truth+tol)).sum()) for tol in (.1,.05)]
                        cache[i,j] = val
                    values.append(val)
                trial[str(p)] = dict(ready=ready,correct=np.sum(values,0).tolist(),per_view=values)


def run(n,a):
    names = [m for m in FOLDS if m!=n]
    train = training_set(a,names)
    old = training(data_for(a.proxy,names),names,True)
    prev = json.loads((ROOT/f"results/s3/live/{n}.json").read_bytes())
    rec = json.loads((OUT/"maps.json").read_bytes())["clips"][n]
    seq = Sequence(a.work/ROOMS[n]/"sequence.json",1)
    if seq.sha!=rec["manifest"] or seq.sha!=prev["manifest"]:
        raise ValueError("sequence drift")
    items = []
    origin = np.array(seq.maps[0]["T_wc"])[:3,3]
    for f,h in zip(seq.mapping(),rec["inputs"],strict=True):
        m,code = prepare(f,origin,rec["factor"])
        if code!=h:
            raise ValueError("wrong map input")
        items.append(SensorFrame(m.uid,m.time,m.K,m.rgb,m.depth))
    low,full,graph = Tiled("cuda",blur_var=.09/16),Tiled("cuda"),Occlusion()
    jobs = {"keep":(None,None,None)}
    seeds = (11,) if a.part=="timing" else (29,47)
    designs = MODELS
    if a.part in ("split","routes"):
        seeds = (11,29,47)
        designs = ("physical_split","local_split")
    if a.part=="routes":
        designs = ("physical_split",)
        locked = json.loads((ROOT/f"results/s4/split/{n}.json").read_bytes())
    for seed in seeds:
        for k in designs:
            if k=="mlp_mean":
                net = previous_fit(S3[k],old,seed)[0]
                if state(net)!=prev["arms"][f"switch_mlp_mean_{seed}"]["weights"]:
                    raise ValueError("old weights not reproduced")
            else:
                net = Readout(fit(train,k,seed)[0]).eval()
            if a.part=="routes":
                if state(net)!=locked["arms"][f"{k}_{seed}"]["weights"]:
                    raise ValueError("same fitted state required")
                for route in ("wrong","self","off"):
                    jobs[f"{route}_{seed}"] = (Readout(net.model,route).eval(),graph,state(net))
                continue
            jobs[f"{k}_{seed}"] = (net,graph if k.startswith(("physical","local")) else None,state(net))
    maps,logs,times = {},{},{}
    orders = [list(jobs)]
    if a.part=="timing":
        # Warm the full render, the trial depth routine and the native graph.
        for k in ("physical_11","query_log_11"):
            model,g,_ = jobs[k]
            build(items[:3],"network",low,full,model,shared=True,guard="switch",graph=g)
        orders.append(list(reversed(orders[0])))
    for j,order in enumerate(orders):
        for k in order:
            model,g,h = jobs[k]
            row,fields = build(items,"network" if model is not None else "keep",low,full,model,
                              shared=True,guard="switch" if model is not None else "free",graph=g)
            if row["centres"]!=prev["arms"]["keep"]["centres"]:
                raise ValueError("trajectory drift")
            decisions = [e for e in row["events"] if "edit" in e]
            if [e["edit"]["cohort"] for e in decisions]!=[e["edit"]["cohort"] for e in prev["arms"]["keep"]["events"] if "edit" in e]:
                raise ValueError("ID drift")
            states = [e["state"] for e in decisions]
            if not j:
                logs[k] = dict(weights=h,states=states,centres=row["centres"],
                               actions=[e["edit"]["actions"] for e in decisions],
                               balance=[e["edit"].get("balance") for e in decisions])
                maps[k] = fields
            elif logs[k]["states"]!=states:
                raise ValueError("rotating order changed map")
            if a.part=="timing":
                times.setdefault(k,[]).append(dict(elapsed=[e["ms"] for e in row["events"]],
                    graph_ms=[e["edit"].get("graph_ms",0.) for e in decisions],
                    forward_ms=[e["edit"]["network_ms"] for e in decisions],
                    decision_ms=[e["edit"]["decision_ms"] for e in decisions]))
            print(n,j,k,round(row["mean_ms"],1),flush=True)
    evaluate(seq,rec,items,maps,logs,times,full)
    for k in ("keep",*(f"mlp_mean_{s}" for s in seeds if "mlp_mean" in designs)):
        target = prev["arms"]["keep" if k=="keep" else "switch_"+k]
        for c in ("arrival","final"):
            if logs[k][c]["per_view"]!=target[c]["per_view"]:
                raise ValueError("control drift")
    return dict(name=n,manifest=seq.sha,train=names,torch=str(torch.__version__),arms=logs,
                timing=times,orders=orders)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    for k in ("proxy","graph","label","folder"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--part",choices=("timing","replicas","split","routes"),required=True)
    p.add_argument("--names",nargs="+",choices=(*FOLDS,"meeting"),default=[*FOLDS,"meeting"])
    a = p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    for n in a.names:
        out = a.folder/(n+".json")
        if out.exists():
            raise FileExistsError(out)
        result = run(n,a)
        with out.open("x",encoding="utf8",newline="") as f:
            json.dump(result,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
