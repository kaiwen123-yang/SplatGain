"""Frozen v5 interventions. Preserve observations, solver, prediction heads and terminal actuation."""
from pathlib import Path
from types import MethodType
from unittest.mock import patch
import json
import os
import sys
import torch
import torch.nn.functional as F
from experiments import v5_fit as fit,v5_second as second,v5_score as evaluation,v4_controls as emit
from experiments.v5_data import DEV,PRIVATE
from experiments.v5_delivery import predict
from experiments.v4_queue import ROOT,atomic,run,sha
from experiments.v4_sources import read

V5=Path(os.environ["SG_V5"])
OUT=ROOT/"probe"
GROUPS={"pool":("pool","self_gate","broadcast","cross_mean","ungated"),
        "joint":("joint","uniform","self_value","transfer","zero_attn")}
ARMS=sum(GROUPS.values(),())


def intervene(layer,x):
    n,t,w=x.shape
    q,k,v=layer.qkv(layer.norm(x)).view(n,t,3,layer.heads,-1).unbind(2)
    if layer.pool:
        local=v*q.sigmoid()
        shared=(v*k.sigmoid()).mean(1,keepdim=True)
        value={"pool":local+shared,"broadcast":shared.expand_as(local),"self_gate":local,
               "cross_mean":local+shared.roll(max(1,n//2),0),"ungated":.5*v+shared}[layer.mode]
        if layer.mode=="pool":
            layer.info=[float(y.float().square().mean().sqrt()) for y in (local,shared,local+shared)]
    else:
        if layer.mode=="joint":
            # Subsample frames only to summarize attention. Forward path uses the original kernel.
            a,h=[y[::max(1,n//6)][:6].float().transpose(1,2)for y in (q,k)]
            p=(a@h.transpose(-1,-2)/(a.size(-1)**.5)).softmax(-1)
            layer.info=[float(z) for z in ((-p*p.clamp_min(1.e-20).log()).sum(-1).exp().mean(),
                      p.amax(-1).mean(),p.diagonal(dim1=-1,dim2=-2).mean())]
        v0=v.roll(max(n//2,1),0) if layer.mode=="transfer" else v
        if layer.mode in ("transfer","joint"):
            value=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),
                        v0.transpose(1,2)).transpose(1,2)
        elif layer.mode=="uniform":
            value=v.mean(1,keepdim=True).expand_as(v)
        elif layer.mode=="zero_attn":
            value=torch.zeros_like(v)
        else:
            value=v
    y=x+layer.proj(value.reshape(n,t,w))
    return y+layer.ffn(y)


@torch.inference_mode()
def build(s):
    torch.cuda.set_per_process_memory_fraction(.15)
    dest=OUT/"maps"/s
    dest.mkdir(parents=True,exist_ok=True)
    records=[]
    stats=[]
    b=second.attach(s)
    old=json.loads((V5/"competitive/maps"/s/"sealed.json").read_text())
    for name,methods in GROUPS.items():
        with second.setup(),patch.object(fit,"FITS",V5/"competitive/trained"):
            net,h=fit.restore(name,11)
        original,=[r for r in old if r["arm"]==name+"_11"]
        assert original["model"]==h
        for layer in net.layers:
            layer.forward=MethodType(intervene,layer)
        for branch in methods:
            for layer in net.layers:
                layer.mode=branch
            g,x,_,head=predict(b,net,"on")
            q=second.compact(dest,branch,g,x,head,h,b)
            if name==branch:
                for j,layer in enumerate(net.layers):
                    stats.append(dict(scene=s,layer=j,family=name,x=layer.info[0],y=layer.info[1],z=layer.info[2]))
                print(s,name,"repeat",q["field"]==original["field"])
            records.append(dict(scene=s,**q))
        del net
    atomic(dest/"sealed.json",records)
    atomic(dest/"stats.json",stats)


def score(s):
    (OUT/"results").mkdir(exist_ok=True)
    with patch.multiple(evaluation,MAPS=OUT/"maps",ARMS=ARMS,ALL=("compact",*ARMS)),patch.object(emit,"ROOT",OUT):
        evaluation.score(s)
    rows=read(OUT/"results"/("panel_"+s+".csv"))
    old=read(V5/"competitive/results"/("panel_"+s+".csv"))
    assert rows[0]["sse"]==old[0]["sse"]
    for q in rows:
        if q["arm"] in GROUPS:
            before,=[r for r in old if r["arm"]==q["arm"]+"_11"]
            assert abs(float(q["ok10_pct"])-float(before["ok10_pct"]))<.01


def queue():
    jobs={"build_"+s:(set(),"v6_probe",["build",s],["probe/maps/"+s+"/sealed.json","probe/maps/"+s+"/stats.json"]) for s in DEV}
    prior=set(jobs)
    for s in DEV:
        jobs["read_"+s]=(prior,"v6_probe",["read",s],["probe/results/panel_"+s+".csv"])
    run("probe",jobs,5)
    scores=[]; stats=[]; maps=[]
    for s in DEV:
        d=OUT/"maps"/s
        r=json.loads((d/"sealed.json").read_text())
        assert tuple(q["arm"]for q in r)==ARMS
        assert all(sha(d/(q["arm"]+".sgx"))==q["field"] for q in r)
        scores+=read(OUT/"results"/("panel_"+s+".csv"))
        if s not in PRIVATE:
            stats+=json.loads((d/"stats.json").read_text())
            maps+=r
    for key,group in [("probe",scores),("components",stats),("fields",maps)]:
        emit.save(key,group)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        {"build":build,"read":score}[sys.argv[1]](sys.argv[2])
    else:
        queue()
