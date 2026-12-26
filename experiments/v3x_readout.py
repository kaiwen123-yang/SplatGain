"""Paired intervention on the depth readout. No private raw or block images exported."""
from collections import defaultdict
from pathlib import Path
import os
import sys
import cv2
import numpy as np
import torch
import gsplat

from experiments.v3h_render import scene,digest
from experiments.v3h_stream_report import read,publish
from experiments.v3i_render import rank_blocks
from experiments.v3e_measure import read as ground_truth
from experiments.v3e_paired import support
from experiments.v3v_field_score import refs

BASE = Path(os.environ["BASE"])
COR = Path(os.environ["COR"])
PUB = Path(__file__).resolve().parents[1]/"results/v3x"
METHODS = ("limit_ddd","limit_full","limit_optical","limit_dense","limit_attention")
PAIRS = (("limit_full","limit_optical"),("limit_dense","limit_attention"))
LAYERS = ("L1","L2","L6","L18","L54","all","missing")


def locations(n,a):
    if a=="limit_ddd":
        return COR/f"limit/{n}/maps/{a}",COR/f"score/{n}/P1/{a}/X1"
    path = BASE/("fields" if a=="limit_full" else "wide_private")/str(n)/a
    return path,path/"scores"


def load(n,a,K):
    src,d = locations(n,a)
    model = src/"field.npz"
    with np.load(model) as z:
        cams, offsets = z["anchors"],z["offsets"]
    with np.load(COR/f"paths/{n}/track.npz") as t:
        assert np.array_equal(cams,t["poses"][1::3])
    tensor = torch.as_tensor(K,device="cuda",dtype=torch.float32)[None].clone()
    tensor[:,:2,2] += .5
    return dict(values=scene(model)[:5],K=tensor,cams=cams,offsets=offsets,sha=digest(model))


def depth(packet,T):
    if not np.isfinite(T).all():
        blank = torch.zeros((480,640),device="cuda")
        return blank,blank,torch.full_like(blank,6,dtype=torch.long)
    V = torch.as_tensor(np.linalg.inv(T),device="cuda",dtype=torch.float32)[None]
    def render(g):
        img,a,_ = gsplat.rasterization(*g,V,packet["K"],640,480,packed=False,near_plane=.05,
                         eps2d=.09,render_mode="RGB+ED",backgrounds=V.new_full((1,3),.05))
        return img[0,:,:,3],a[0,:,:,0]>=.5
    values = packet["values"]
    z,hit = render(values)
    union = torch.where(hit,z,0.)
    local = union
    ids = torch.where(hit,5,6)
    layers = list(rank_blocks(packet["cams"],T,packet["offsets"]))
    for k in range(len(layers)-1,-1,-1):
        group = [torch.cat([x[lo:hi] for _,lo,hi in layers[k]]) for x in values]
        candidate,ok = render(group)
        ids = torch.where(ok,k,ids)
        local = torch.where(ok,candidate,local)
    return union,local,ids


def tally(z,gt):
    ok = z>0
    err = z.double()-gt
    return torch.stack((ok.sum(),(ok&(err.abs()<=.1)).sum(),(ok&(err<-.1)).sum(),
                        torch.where(ok,err.abs(),0.).sum(),torch.where(ok,err.abs().clamp_max(1),1.).sum())).double()


def check(n):
    meta,main,clock,K,poses,order = refs(n)
    gt = COR/"indoor_check_1219/reference"
    models = {a:load(n,a,K) for a in METHODS}
    counters = defaultdict(lambda:torch.zeros(5,device="cuda",dtype=torch.float64))
    transitions = {p:torch.zeros((7,7,3),device="cuda",dtype=torch.long) for p in PAIRS}
    for j,i in enumerate(order):
        mm = ground_truth(gt/f"{i}.depth",(480,640),"<u2")
        valid,depth_m,_ = support(mm)
        assert int(valid.sum())==int(clock[j]["valid"])
        pick = torch.as_tensor(np.flatnonzero(valid),device="cuda")
        truth = torch.as_tensor(depth_m,device="cuda",dtype=torch.float64)
        batch = {}
        for a in METHODS:
            raw,standard,band = [x.reshape(-1)[pick] for x in depth(models[a],poses[i])]
            for label,z in (("union",raw),("tier",standard)):
                counters[a,label] += tally(z,truth)
            batch[a] = band,(standard>0)&((standard.double()-truth).abs()<=.10)
        for p in PAIRS:
            left,A = batch[p[0]]
            right,B = batch[p[1]]
            addr = left*7+right
            counts = torch.stack((torch.ones_like(addr),A.long(),B.long()),1)
            transitions[p].view(49,3).index_add_(0,addr,counts)
        if j%80==0:
            print(n,j,len(order),flush=True)
    records = []
    switch = []
    total = sum(int(r["valid"]) for r in clock)
    for (a,label),v in counters.items():
        hit,correct,near,mae,capped = v.tolist()
        if label=="tier":
            src,d = locations(n,a)
            if (d/"scores.csv").exists():
                verify = sum(int(float(r["ok10"])) for r in read(d/"scores.csv"))
                assert int(correct)==verify,(n,a,correct,verify)
        records.append(dict(fold=n,arm=a,render=label,frames=len(order),valid=total,
                            hit=int(hit),correct=int(correct),near=int(near),abs_m=mae,capped_m=capped,
                            model=models[a]["sha"]))
    for (a,b),v in transitions.items():
        assert int(v[:,:,0].sum())==total
        for i in range(7):
            for j in range(7):
                all_,left,right = v[i,j].tolist()
                switch.append(dict(fold=n,source=a,target=b,before=LAYERS[i],after=LAYERS[j],
                                   valid=all_,left=left,right=right,net=right-left))
    publish(BASE/"run/output",f"layers_{n}",records)
    publish(BASE/"run/output",f"changes_{n}",switch)


def collect():
    rows = sum((read(BASE/f"run/output/layers_{n}.csv") for n in [1,2,3]),[])
    changes = sum((read(BASE/f"run/output/changes_{n}.csv") for n in [1,2,3]),[])
    assert len(rows)==30 and len(changes)==294
    # The readout and parent scorers can run concurrently. Close every pair after both finish.
    for r in rows:
        if r["render"]!="tier":
            continue
        src,folder = locations(int(r["fold"]),r["arm"])
        assert digest(src/"field.npz")==r["model"]
        full = read(folder/"scores.csv")
        assert len(full)==int(r["frames"])
        for item,key in (("valid","valid"),("correct","ok10")):
            assert sum(int(float(q[key])) for q in full)==int(r[item])
    out = []
    effect = []
    for n in ("1","2","3","0"):
        for a in METHODS:
            for renderer in ("union","tier"):
                data = [r for r in rows if r["arm"]==a and r["render"]==renderer and n in (r["fold"],"0")]
                assert len(data)==(3 if n=="0" else 1)
                def total(k):
                    return sum(float(q[k]) for q in data)
                valid = total("valid")
                if n=="0":
                    assert valid==182225898 and total("frames")==1158
                out.append(dict(fold=n,arm=a,render=renderer,valid=int(valid),ok10_pct=100*total("correct")/valid,
                       miss_pct=100*(1.-total("hit")/valid),near_pct=100*total("near")/valid,
                       mae_cm=100*total("abs_m")/total("hit"),capped_cm=100*total("capped_m")/valid))
        for a,b in PAIRS:
            data = [r for r in changes if r["source"]==a and n in (r["fold"],"0")]
            for label,fn in (("same",lambda u:u["before"]==u["after"]),("changed",lambda u:u["before"]!=u["after"])):
                part = [r for r in data if fn(r)]
                effect.append(dict(fold=n,left=a,right=b,layer=label,valid=sum(int(q["valid"]) for q in part),
                                   net=sum(int(q["net"]) for q in part)))
    for name,z in (("readout",out),("switches",effect),("transitions",changes),("raw_totals",rows)):
        publish(PUB,name,z)
    print("verified",len(rows),len(changes))


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.11)
    with torch.inference_mode():
        if sys.argv[1]=="collect":
            collect()
        else:
            check(int(sys.argv[1]))
