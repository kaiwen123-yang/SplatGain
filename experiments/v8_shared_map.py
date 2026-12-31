"""Equally budgeted shared operators and same-weight causal interventions."""
from time import perf_counter
from unittest.mock import patch
import os
import sys

import torch
from experiments.v4_queue import ROOT, run, atomic
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_contact_data import CHECK, VALID, load, source
from experiments.v8_contact_map import sensors
from experiments.v8_refit_fields import encode_pair
from experiments.v8_shared_train import SETTINGS, SEEDS, restore, queue as train
from experiments.v8_store import gpu, init, V7, store, reopen
from experiments.v8_table import open_field
from experiments.v8_transfer import queries
from splatgain import v8_shared as operator


BASES = tuple(f"{m}_{n}"for n in SEEDS for m in SETTINGS)
VARIANTS = ("nobias","fixed","swap","mute","misplace","independent","newonly","oldonly")
GRAPH = ("piece","camera","pieces_map","wrong")
ARMS = (*BASES, *VARIANTS, *("use_"+key for key in GRAPH), "longer")
HOME = ROOT/"shared_maps"


def modifier(function, records):
    def measure(*args, **kw):
        graph = args[8]
        sol, relative = function(*args, **kw, diagnostics=True)
        group = graph.camera
        vec = sol.twist
        # A physical ID must give exactly the same solution for every member of the block.
        unique = torch.full((graph.cameras,),len(group),device=group.device,dtype=torch.long)
        chosen = unique.scatter_reduce(0, group, torch.arange(len(group),device=group.device),"amin")
        assert torch.equal(vec,vec[chosen[group]])
        records.append(torch.stack([relative,sol.leverage.mean(),sol.twist.square().mean().sqrt(),
                                    sol.new.abs().mean(),sol.old.abs().mean()]))
        return sol
    return measure


@torch.inference_mode()
def build(s):
    init()
    dest = HOME/s
    dest.mkdir(exist_ok=False,parents=True)
    raw,pair,batch,y = load(s)
    assert y is None
    t = sensors(s)[0]
    batch["axial"] = t[batch["camera"],:3,2]
    graphs = {mode:operator.links(batch,mode)for mode in ("physical",*GRAPH)}
    graphs["longer"] = operator.links(batch,iterations=24)
    entries,metrics = [],[]
    solver = operator.solve
    for arm in ARMS:
        variant = "live"
        if arm in BASES:
            k, seed = arm.rsplit("_",1)
            net = restore(k,int(seed))
            mode = SETTINGS[k][1]
            if arm=="shared_11":
                reference = net
        else:
            net = reference
            mode = "physical"
            if arm in VARIANTS:
                variant=arm
            elif arm=="longer":
                mode=arm
            else:
                mode=arm.removeprefix("use_")
        batch["graph"] = graphs[mode]
        records=[]
        torch.cuda.synchronize()
        start = perf_counter()
        with patch.object(operator,"solve",modifier(solver,records)):
            edited,count,_ = net(pair,batch,variant)
        torch.cuda.synchronize()
        infer=perf_counter()-start
        assert len(records)==2 and torch.isfinite(torch.stack(records)).all()
        buf, a, b = encode_pair(raw,edited,count)
        entries.append(store(dest,arm,buf,len(raw)))
        q = graphs[mode]
        columns = {}
        for i,rec in enumerate(records):
            columns.update(dict(zip((f"{k}_{i+1}"for k in ("residual","leverage","twist","expose","offset")),
                                    rec.tolist(),strict=True)))
        metrics.append(dict(scene=s,arm=arm,old=a,new=b,bytes=len(buf),groups=len(batch["r"]),
                            cameras=q.cameras,variables=q.points,steps=q.iterations,forward_check_s=infer,**columns))
    atomic(dest/"sealed.json",entries)
    save("shared_write_"+s,metrics)


@torch.inference_mode()
def grade(s):
    init()
    from experiments import v8_panel
    from experiments.v5_packets import inputs
    from experiments.v8_contact_data import base
    start = source(s)[1] if s in VALID else inputs(V7/"inputs"/s)[-1]
    fields = [("compact",(gpu(start),),"standard"), ("separate",open_field(base(s)),"near")]
    fields.extend((a,open_field(data),"near")for a,data in reopen(HOME/s,ARMS))
    with patch.object(v8_panel,"probes",queries if s in VALID else v8_panel.probes):
        panel=v8_panel.score(s,fields)
    anchors = {v["arm"]:v for v in read(ROOT/"results/contact_read.csv")if v["scene"]==s}
    for r in panel[:2]:
        assert all(int(anchors[r["arm"]][k])==r[k] for k in
                   ("ok2","ok10","close","distant","miss","sse","obj3_hit","obj7_hit"))
    for r in panel[2:]:
        assert r["ok10"]-panel[1]["ok10"] == r["vs_fix"]-r["vs_break"]
    save("shared_read_"+s,panel)


def queue():
    train()
    jobs={}
    for s in CHECK:
        files=[f"shared_maps/{s}/{k}.bin"for k in ARMS]
        jobs["build_"+s]=(set(),"v8_shared_map",["build",s],files+[
            f"shared_maps/{s}/sealed.json",f"results/shared_write_{s}.csv"])
    deps=set(jobs)
    for s in CHECK:
        jobs["score_"+s]=(deps,"v8_shared_map",["grade",s],[f"results/shared_read_{s}.csv"])
    run("shared_maps",jobs,4)
    for stage in ("write","read"):
        save("shared_"+stage,[r for s in CHECK for r in read(ROOT/f"results/shared_{stage}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,site=sys.argv[1:]
        assert site in CHECK
        {"build":build,"grade":grade}[task](site)
    else:
        queue()
