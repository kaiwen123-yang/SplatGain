"""Intervene on layer selection or visibility without touching the input map."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import torch
import gsplat
from experiments.v3x_readout import (BASE, COR, PUB as PREV, PAIRS, load, support, ground_truth, rank_blocks,
                                      refs, tally, read, publish)
from splatgain.v3y_read import first, lookup, consensus
from splatgain.v3i_fusion import pose_cost

PUB = PREV.parent/"v3y"
OUT = BASE/"select"
KEYS = ("valid","edge","hit","correct","near","abs_m","capped_m","edge_ok","ok2","severe")


def render(model,T):
    V = torch.as_tensor(np.linalg.inv(T),device="cuda",dtype=torch.float32)[None]
    cloud = model["values"]
    def cast(subset):
        g = cloud if not subset else [torch.cat([v[a:b] for _,a,b in subset]) for v in cloud]
        im,alpha,_ = gsplat.rasterization(*g,V,model["K"],640,480,packed=False,eps2d=.09,near_plane=.05,
                          render_mode="RGB+ED",backgrounds=V.new_full((1,3),.05))
        return torch.stack((im[0,:,:,3],alpha[0,:,:,0]))
    layers = list(rank_blocks(model["cams"],T,model["offsets"]))
    z,a = torch.stack([cast(b) for b in layers]+[cast(None)],1)
    sequence = sum(layers[:3],[])
    ids = [s[0] for s in sequence]
    cost = torch.as_tensor(pose_cost(model["cams"][ids],T),device="cuda",dtype=z.dtype)
    iz,ia = torch.stack([torch.stack([z[0],a[0]])]+[cast([s]) for s in sequence[1:]],1)
    rule = first(a)
    native = lookup(z,a,rule)
    return (z,a,rule),dict(native=native,relaxed=lookup(z,a,first(a,.15)),
                               median=consensus(iz,ia,cost,native))


def pair(A,B,T):
    if not np.isfinite(T).all():
        empty = torch.zeros((480,640),device="cuda")
        return [dict.fromkeys(["native","relaxed","median","cross"],empty) for _ in range(2)]
    (za,aa,ra),a = render(A,T)
    (zb,ab,rb),b = render(B,T)
    a["cross"] = lookup(za,aa,rb)
    b["cross"] = lookup(zb,ab,ra)
    return a,b


@torch.inference_mode()
def run(n):
    meta,main,clock,K,poses,ids = refs(n)
    ref = COR/"indoor_check_1219/reference"
    OUT.mkdir(exist_ok=True)
    previous = read(PREV/"raw_totals.csv")
    items = []
    for left,right in PAIRS:
        models = [load(n,a,K) for a in (left,right)]
        assert all(np.array_equal(models[0][k],models[1][k]) for k in ("cams","offsets"))
        totals = defaultdict(lambda:torch.zeros(len(KEYS),device="cuda",dtype=torch.double))
        for j,i in enumerate(ids):
            fields = pair(*models,poses[i])
            valid,d,e = support(ground_truth(ref/f"{i}.depth",(480,640),"<u2"))
            assert int(valid.sum())==int(clock[j]["valid"])
            index = torch.as_tensor(np.flatnonzero(valid),device="cuda")
            truth = torch.as_tensor(d,device="cuda")
            edge = torch.as_tensor(e,device="cuda")
            for arm,methods in zip((left,right),fields,strict=True):
                for rule,depth in methods.items():
                    z = depth.flatten()[index]
                    count = tally(z,truth)
                    err = (z.double()-truth).abs()
                    good = (z>0.) & (err<=.1)
                    extra = torch.stack([(good&edge).sum(),((z>0.)&(err<=.02)).sum(),((z>0.)&(err>1.)).sum()])
                    record = torch.cat([count.new_tensor([len(d),int(e.sum())]),count,extra])
                    totals[arm,rule] += record
            if j%80==0:
                print(n,left,j,len(ids),flush=True)
        for (a,rule),v in totals.items():
            r = dict(zip(KEYS,v.tolist(),strict=True))
            assert np.isfinite(v.cpu().numpy()).all()
            original, = [x for x in previous if int(x["fold"])==n and x["arm"]==a and x["render"]=="tier"]
            assert int(original["valid"])==r["valid"]
            assert original["model"]==models[int(a==right)]["sha"]
            if rule=="native":
                assert int(original["correct"])==r["correct"] and int(original["hit"])==r["hit"]
            selector = (right if a==left else left) if rule=="cross" else a
            items.append(dict(fold=n,arm=a,rule=rule,selector=selector,**r))
    publish(OUT,f"fold{n}",items)
    print("verified",n,len(items),flush=True)


def collect():
    data = sum((read(OUT/f"fold{n}.csv") for n in (1,2,3)),[])
    assert len(data)==48
    tables = []
    for a in sum(PAIRS,()):
        for rule in ("native","cross","relaxed","median"):
            series = [r for r in data if r["arm"]==a and r["rule"]==rule]
            assert {r["fold"] for r in series}=={"1","2","3"}
            for n in ("1","2","3","0"):
                y = {k:sum(float(r[k]) for r in series if n in ("0",r["fold"])) for k in KEYS}
                valid,hit = y["valid"],y["hit"]
                assert n!="0" or valid==182225898
                tables.append(dict(fold=n,arm=a,rule=rule,selector=series[0]["selector"],
                          ok10_pct=100*y["correct"]/valid,edge10_pct=100*y["edge_ok"]/y["edge"],
                          ok2_pct=100*y["ok2"]/valid,miss_pct=100*(1.-hit/valid),mae_cm=100*y["abs_m"]/hit,
                          capped_cm=100*y["capped_m"]/valid,near_pct=100*y["near"]/valid,
                          severe_hit_pct=100*y["severe"]/hit))
    publish(PUB,"selection",tables)
    publish(PUB,"selection_counts",data)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.075)
    if sys.argv[1]=="collect":
        collect()
    else:
        run(int(sys.argv[1]))
