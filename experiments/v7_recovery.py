"""Frozen three-factor recovery on separate RGB-D queries, including the six later sources.

This is a map repair diagnostic: the proposed trajectory never moves the scoring cameras.
The original, unchanged and damaged inputs are all serialized and scored as delivered.
"""
from functools import partial
import os
import sys
import json
from unittest.mock import patch
import numpy as np
import torch
from experiments.v7_map import ROOT,sha,run,atomic,read,emit,setup
from experiments import v7_challenge as conditions,v7_offers as offers,v7_graph as graph
from experiments.v7_equal import bank
from experiments.v7_neighbors import attach
from experiments.v7_material import restore as material
from experiments.v7_value import restore as value
from experiments.v7_anchor import restore as anchor
from experiments.v7_layered import propose
from experiments.v7_protect import BASE
from experiments.v5_summary import verify_group
from splatgain.v5_wire import encode,decode

DEST=ROOT/"recovery"
MODELS=dict(anchor=anchor,material=material,value=value,graph=partial(graph.restore,"graph"),
            scaled=partial(graph.restore,"scaled"))
BLOCKED=("mute","permute","fixed")
ARMS=["damaged","original"]+[f"{step}_{key}"for step in MODELS for key in BASE]+[
         f"{step}_{flag}"for step in ("graph","scaled")for flag in BLOCKED]


def release(p,a,cloud,h):
    g=cloud.float().cpu().numpy() if torch.is_tensor(cloud) else cloud
    value=encode(g)
    decoded=decode(value)
    assert np.isfinite(decoded).all() and (decoded[:,7:10]>0).all()
    file=p/(a+".sgx")
    file.with_suffix(".part").write_bytes(value)
    file.with_suffix(".part").replace(file)
    return dict(arm=a,field=sha(file),model=h,points=len(g),size=len(value))


def save_model(p,x,b,out,h):
    candidate=out["field"]
    n=len(b["g"])
    code=torch.cat([candidate[:n],candidate[n:][candidate[n:,10]*255>.5]])
    return release(p,x,code,h)


@torch.inference_mode()
def build(i):
    setup()
    torch.cuda.set_per_process_memory_fraction(.13)
    trials=conditions.load(i)
    cache={}
    for s,v,b,y,U,T,d,k in trials:
        p=DEST/v/"maps"/s
        assert s in conditions.DATA and s not in ("lap1","lap2","lap3")
        p.mkdir(exist_ok=True,parents=True)
        attach(b,s,"challenge",v)
        c,z,K,P,g=conditions.source(s,"direct")if s in conditions.PUBLIC else conditions.transfer(s)
        ids=np.unique(np.rint(np.linspace(0,len(P)-1,min(len(P),12))).astype(int))
        assert np.array_equal(P[ids],T)
        assert np.allclose(k,K)
        assert np.max(abs(z[ids].astype("f")/5000.-d.cpu().numpy()))<1.e-6
        b["offer"],b["eligible"]=offers.compute(b,c[ids],z[ids],k,offers.pose(b),*bank(b))
        b["offer"]=b["offer"].half().float()
        assert "target"not in b and "teach"not in b
        cache[s,v]=[release(p,"damaged",b["g"],"none"),release(p,"original",g,"none")]
    report=[]
    for name,restore in MODELS.items():
        for a in BASE:
            kind,j=a.split("_")
            net,h=restore(kind,int(j))
            control=BLOCKED if name in ("graph","scaled")and a=="joint_11"else ()
            for flag in ("live",*control):
                label=name+"_"+(a if flag=="live"else flag)
                for s,v,b,y,U,T,d,k in trials:
                    pred=propose(net,b,flag)
                    # Make the file immutable for this readout before computing even writer-side diagnostics.
                    cache[s,v].append(save_model(DEST/v/"maps"/s,label,b,pred,h))
                    before=conditions.distances(T,U)
                    report.append(dict(scene=s,variant=v,arm=label,before_mm=before["mm"],before_deg=before["deg"],
                        **conditions.confusion(pred,y),**conditions.outcome(pred,b,y,U,T,d,k)))
                    del pred
            del net
            print(name,a,len(report))
    for (s,v),items in cache.items():
        by={r["arm"]:r for r in items}
        assert len(items)==len(by)==len(ARMS)
        atomic(DEST/v/"maps"/s/"sealed.json",[by[a]for a in ARMS])
    emit.save(f"recovery_writes_{i}",report)


def gather(s,v):
    d=DEST/v/"maps"/s
    rec=json.loads((d/"sealed.json").read_text())
    assert [t["arm"] for t in rec]==ARMS
    return rec


def assess(s,v):
    from experiments import v5_score as scoring,v7_unseal as extra
    from experiments.v3w_quality import planes
    def fields(scene):
        assert s==scene
        result={}
        for item in gather(s,v):
            a=item["arm"]
            f=DEST/v/"maps"/s/(a+".sgx")
            assert sha(f)==item["field"]
            result[a]=planes(torch.tensor(decode(f.read_bytes()),device="cuda"))
        return result
    d=DEST/v
    (d/"results").mkdir(exist_ok=True)
    probes=scoring.probes if s in conditions.PUBLIC else extra.probes
    with patch.multiple(scoring,fields=fields,probes=probes,ALL=tuple(ARMS),BATCH=4), \
            patch.object(extra,"DEST",d),patch.object(emit,"ROOT",d):
        scoring.score(s)


def queue():
    for tag,n in (("challenge_inputs",6),("anchor",26),("material",26),("value",26),
                  ("graph",26),("scaled",26),("neighbors",6)):
        verify_group(ROOT,tag,n)
    groups=conditions.DATA
    tasks={}
    for i in range(6):
        names=[f"recovery/{v}/maps/{s}/sealed.json"for s in groups[i::6]for v in conditions.VARIANTS]
        tasks[f"chunk_{i}"]=(set(),"v7_recovery",["build",str(i)],[*names,f"results/recovery_writes_{i}.csv"])
    deps=set(tasks)
    for s in groups:
        for v in conditions.VARIANTS:
            tasks[f"read_{s}_{v}"]=(deps,"v7_recovery",["assess",s,v],[f"recovery/{v}/results/panel_{s}.csv"])
    run("recovery",tasks,5)
    results=[];files=[]
    for v in conditions.VARIANTS:
        for s in groups:
            table=read(DEST/v/"results"/f"panel_{s}.csv")
            assert [t["arm"] for t in table]==ARMS
            results.extend([dict(variant=v,**q)for q in table])
            files.extend([dict(scene=s,variant=v,**q)for q in gather(s,v)])
    emit.save("recovery_maps",files)
    emit.save("recovery_views",results)
    emit.save("recovery_writes",[v for i in range(6)for v in read(ROOT/"results"/f"recovery_writes_{i}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="build":
        build(int(sys.argv[2]))
    else:
        assess(*sys.argv[2:])
