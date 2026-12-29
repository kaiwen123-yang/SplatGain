"""Localize where physical constraints enter a frozen material network. No map optimization."""
import json
import os
import sys
from unittest.mock import patch
import numpy as np
import torch
from experiments.v7_map import ROOT,run,source,setup,read,emit
from experiments.v7_data import PUBLIC,distort,location,EVAL
from experiments.v7_causes import camera,distances
from experiments.v7_material import restore as material
from experiments.v7_value import restore as priced
from experiments.v7_offers import load
from experiments.v7_protect import BASE
from splatgain.v7_shared import blocks,solve


def test(model,b,U,T):
    local={}
    real=model.terminal
    def record(bank,z,r,w,prior,fixed,variant):
        world,mass=model.matched(bank,z,r,variant)
        local.update(graph=world,mass=mass,w=w,prior=prior)
        result=real(bank,z,r,w,prior,fixed,variant)
        local["displacement"]=result[2][0]
        return result
    with patch.object(model,"terminal",side_effect=record),torch.autocast("cuda",dtype=torch.bfloat16):
        out=model(b,write=False)
    x=out["x"]
    world,a,w,p=(local[k]for k in ("graph","mass","w","prior"))
    mu,P=p
    base=blocks(world,w,a,p)
    altered=(w[0],torch.ones_like(w[1])*23.,torch.ones_like(w[2])*73.,w[3],w[4])
    other=blocks(world,altered,a,p)
    assert all(torch.equal(x,y)for x,y in zip(base,other))
    x1,v1,d1,_=solve(world,altered,a,p,iterations=3)
    def one(weights,precision):
        return solve(world,w,weights,precision,iterations=3)[:3]
    x0,v0,d0=one(a,p)
    assert torch.allclose(x,x0,atol=1.e-4)
    dx=float((x1-x0).abs().max())
    dd=float((d1-d0).abs().max())
    assert max(dx,dd)<.0001
    assert torch.allclose(d0,local["displacement"],atol=1.e-4)
    empty=torch.zeros_like(a)
    loose=(mu,torch.zeros_like(P))
    anchor=mu*P/(P+6.)
    anchor[:1]=0
    nomatch=one(empty,p)[0]
    noprior=one(a,loose)[0]
    noassociation=one(empty,loose)[0]
    S=base[4][1:]
    diag=S.diagonal(dim1=-2,dim2=-1)
    trace=P[1:].sum(-1)/diag.sum(-1)
    frac=P[1:]/diag
    ids=world["index"]
    n=len(world["g"])
    valid=b["match"]&b["legal"]
    inbank=ids==b["id"][...,None]
    first=a.argmax(-1)
    best=torch.gather(inbank,-1,first[...,None])[...,0]
    # Equal IDs on multiple pixels of one image must be counted as a single camera.
    live=a>.002
    frame=torch.arange(len(a),device=a.device)[:,None,None]
    unique=torch.unique((frame*n+ids)[live])
    multiplicity=torch.bincount(unique%n,minlength=n)
    involved=(multiplicity>0)
    prior_mass=(trace.mean(),frac[:,:3].mean(),frac[:,3:].mean())
    pred=camera(U,x)
    result=dict(writes=len(x),legal=int(b["legal"].sum()),hits=int(valid.sum()),covered=int((inbank.any(-1)&valid).sum()),
          strongest=int((best&valid).sum()),entries=int(involved.sum()),shared=int((multiplicity>=2).sum()),
          other_mass=float((a*(multiplicity[ids]>=2)).sum()),mass=float(a.sum()),same_mass=float((a*inbank).sum()),
          max_dx=dx,max_dd=dd,prior_trace=float(prior_mass[0]),prior_pos=float(prior_mass[1]),prior_rot=float(prior_mass[2]))
    for label,q in (("full",x),("prior",anchor),("no_old",nomatch),("no_prior",noprior),("free",noassociation)):
        moved=camera(U,q)
        result.update({label+"_"+k:v for k,v in distances(T,moved).items()})
        result.update({label+"_shift_"+k:v for k,v in distances(pred,moved).items()})
    return result


@torch.inference_mode()
def run_part(j):
    setup()
    torch.cuda.set_per_process_memory_fraction(.105)
    items=[]
    for s in PUBLIC[j::6]:
        _,z,k,T,g=source(s,"direct")
        ids=np.unique(np.rint(np.linspace(0,len(T)-1,min(len(T),12))).astype(int))
        T=T[ids]
        for v in EVAL:
            b,sup=load(s,"direct",v)
            assert "teach" not in b
            rec=json.loads((location(s,"direct",v)/"seal.json").read_text())
            U,goal,_=distort(T,g,np.random.default_rng(rec["seed"]),v)
            assert np.array_equal(goal,sup["goal"].cpu().numpy())
            items.append((s,v,b,U,T))
    rows=[]
    for group,restore in (("material",material),("value",priced)):
        for arm in BASE:
            kind,seed=arm.split("_")
            net,h=restore(kind,int(seed))
            for s,v,b,U,T in items:
                rows.append(dict(scene=s,variant=v,group=group,arm=arm,model=h,**test(net,b,U,T)))
            print(group,arm,len(rows))
            del net
    emit.save("influence_"+str(j),rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        run_part(int(sys.argv[1]))
    else:
        run("influence",{str(j):(set(),"v7_influence",[str(j)],[f"results/influence_{j}.csv"])for j in range(6)},3)
        data=[v for j in range(6)for v in read(ROOT/"results"/f"influence_{j}.csv")]
        assert len(data)==2*len(PUBLIC)*len(EVAL)*len(BASE)
        emit.save("influence",data)
