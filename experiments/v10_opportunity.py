"""Check whether the fitting set contains recoverable structures after real quantization."""
import json
from pathlib import Path
import numpy as np
import torch

from experiments.v10_protocol import digest, record, write_table
from experiments.v10_maps import held_views, write_file, orient
from experiments.v9_options import TRAIN, DIAGNOSTIC, parent, render, stream, V7
from experiments.v9_partition_maps import selected
from experiments.v9_peaks import LIB, kernel, separate, rule
from experiments.v8_ray_compare import library, counts
from experiments.v8_store import gpu, init
from experiments.v5_score import geometry
from splatgain.v10_pairs import packet
from splatgain.v9_options import statistics
from splatgain.v9_partition import pack, partition, decide
from splatgain.v5_wire import decode


def targets(s):
    if s not in TRAIN + DIAGNOSTIC:
        raise ValueError("non-training data cannot supply a teacher")
    p=V7/"inputs"/s
    path=p/"target.npz"
    assert digest(path)==json.loads((p/"seal.json").read_text())["files"][path.name]
    with np.load(path,allow_pickle=False) as data:
        T=gpu(data["T"])
        assert len(T)==6
        return (T,(525.,525.,319.5,239.5),gpu(data["z"].astype("f")*.0002),
                gpu(data["rgb"],torch.uint8),torch.arange(6,device="cuda")//3)


def optimistic(buf,stats):
    # An action is eligible only when its isolated projected core repairs at
    # least one bad pixel, with no forecast collateral damage on fitting rays.
    rec=pack(buf)
    cost,n,fixed,harm,near=stats.unbind(-1)
    ok=(fixed>0)&(harm==0)&(near==0)
    q=torch.where(ok,1.+fixed.log1p(),-2.)
    choice=partition(q[rec["ids"]],rec["valid"])
    return decide(choice,rec)


def can_learn(r):
    return (r["gain"]>r["harm"] and r["ok2"]>=0 and r["near"]==0 and r["miss"]<=0
            and min(r["r3"],r["r7"])>=0 and r["r3"]+r["r7"]>0)


def audit(buf,stats,analytic,source,base,folder,fn):
    query=geometry(list(held_views(source)))
    k,V,_,d,valid,_,_,_=query
    first=counts(base[...,None],query)[0]
    choice=optimistic(buf,stats)
    action,turn=choice[:2]
    live=action.clone()
    veto=torch.zeros_like(stats[...,0],dtype=torch.bool)
    previous=valid & (base>0.)
    correct=previous & ((base.double()-d).abs()<=.10)
    prior=previous & (base.double()-d<-.10)
    # The 5x5 approximation can miss a tail or a new winner. Re-render
    # the quantized field and remove every offending winner, to a fixed point.
    # This is an existence check on training targets only, never an inference rule.
    rounds=0
    while True:
        proposal,_=selected(buf,(live,*choice[1:]))
        model=gpu(decode(proposal))
        peaks,_=separate(model,V,k[0],480,640,fn)
        predicted,edited=rule(peaks,base,.70)
        diff=predicted.double()-d
        collision=edited & ((valid & ~prior & (diff<-.10)) | (correct & (diff.abs()>.10)))
        if not collision.any():
            break
        ids=peaks[...,7][collision].long().unique()
        assert len(ids)>0 and int(ids.min())>=0 and int(ids.max())<len(live) and (live[ids]>0).all()
        veto[ids,turn[ids],live[ids]-1]=True
        live[ids]=0
        rounds+=1
    write_file(folder,"oracle",proposal)
    torch.save(veto.cpu(),folder/"veto.pt")
    out={}
    for name,raw in (("oracle",proposal),("analytic",analytic)):
        data=(folder/(name+".bin")).read_bytes()
        assert data==raw
        g=gpu(decode(data))
        hi,_=separate(g,V,k[0],480,640,fn)
        z,_=rule(hi,base,.70)
        _,q=counts(torch.stack((base,z),-1),query)
        bad=valid & (z>0) & (z.double()-d<-.10)
        prev=valid & (base>0) & (base.double()-d<-.10)
        v=dict(gain=int(q["gain"]),harm=int(q["harm"]),near=int((bad & ~prev).sum()),
               miss=int(q["miss"]-first["miss"]),ok2=int(q["ok2"]-first["ok2"]),
               r3=int(q["r3_hit"]-first["r3_hit"]),r7=int(q["r7_hit"]-first["r7_hit"]))
        assert v["gain"]-v["harm"]==int(q["ok10"]-first["ok10"])
        out[name]=v
    a=out["oracle"]
    b=out["analytic"]
    assert a["near"]==a["harm"]==0
    return dict(vetoed=int(veto.sum()),passes=rounds,feasible=int(can_learn(a)),missed=int(not can_learn(b) or
                a["gain"]-a["harm"]>b["gain"]-b["harm"] and a["r3"]+a["r7"]>=b["r3"]+b["r7"]),
                **{m+"_"+k:x for m,row in out.items()for k,x in row.items()})

@torch.no_grad()
def one(s,folder,ray,fn):
    assert s in TRAIN+DIAGNOSTIC
    folder.mkdir()
    src=stream(s)
    pair=parent(s)
    ref=render(pair,*src[:3],ray)
    buf,info=packet(src,ref)
    analytic,_=orient(buf,"projected")
    write_file(folder,"analytic",analytic)
    path=folder/"inputs.pt"
    torch.save({k:v.cpu() for k,v in buf.items() if k not in ("bank","origin")},path)
    record(folder/"source.json",dict(input=digest(path),analytic=digest(folder/"analytic.bin")))
    # Training supervision is opened only after the inference packet is committed.
    extra=targets(s)
    t,k,z,c,_=extra
    depth=render(pair,t,k,z,ray)
    idx=torch.arange(len(t),device=t.device)[None].expand(len(buf["owner"]),-1)
    _,stats=statistics(buf["bank"],t,k,z,c,depth,idx)
    assert stats.shape==buf["obs"].shape and torch.isfinite(stats).all()
    torch.save(stats.cpu(),folder/"target.pt")
    data=audit(buf,stats,analytic,extra,depth,folder,fn)
    print(s,info["sites"],info["paired"],data["feasible"],data["missed"],flush=True)
    return dict(window=s,**info,**data)


def prepare(root,n):
    init()
    folder=root/("P"+str(n))
    folder.mkdir()
    ray,fn=library(),kernel(LIB)
    rows=[]
    for s in TRAIN+DIAGNOSTIC:
        if s.startswith("fit"+str(n)+"_"):
            rows.append(one(s,folder/s,ray,fn))
    assert len(rows)==22
    write_table(folder/"opportunity.csv",rows)
