"""Fixed geometry. Compare layer readouts and compute the exact per-centre selection relaxation."""
from collections import Counter
from itertools import islice
import os
import sys
import torch

from experiments.v4_queue import ROOT,run
from experiments.v4_sources import TUM,read
from experiments.v4_controls import save
from experiments.v5_score import probes,geometry
from experiments.v8_composite import CASES as PRIOR,inputs
from experiments.v8_real_grid import CASES as TUM_GRIDS,reopen
from experiments.v8_radiance import layers
from experiments.v8_store import init
from experiments.v8_ray_compare import depth_read,library,counts,READS

from splatgain.v8_alternatives import paired,possible

CASES=TUM_GRIDS+tuple(t for t in PRIOR if t[0]not in TUM)
READERS=("expected","band_ray")
RULES=("supplement","seed","near","far","opacity","blend")


def samples(s,w):
    if s in TUM:
        data=reopen(s,w)
        return layers(data["vector"]),iter(probes(s)),4
    pair,_,iterator,b=inputs(s,w)
    return pair,iterator,b


@torch.inference_mode()
def measure(s,w,limit=None):
    init()
    fn=library()
    pair,iterator,block=samples(s,w)
    iterator=islice(iterator,limit)
    records={m:Counter()for m in READERS}
    policies={(m,k):Counter()for m in READERS for k in RULES}
    views=0
    while batch:=list(islice(iterator,block)):
        ctx=geometry(batch)
        k,v,c,d,valid,edge,lines,lost=ctx
        values=[]
        for g,q in pair:
            z,_,a,_=depth_read(g,v,k[0],480,640,fn)
            values.append((z[..., [READS.index(m) for m in READERS]],a))
        (z0,alpha),(z1,beta)=values
        z0[lost]=0.
        z1[lost]=0.
        for j,m in enumerate(READERS):
            a,b=z0[...,j],z1[...,j]
            fields=dict(paired(a,b,alpha,beta))
            assert tuple(fields)==RULES
            scores=counts(torch.stack(tuple(fields.values()),-1),ctx)
            for rule,u in zip(RULES,scores,strict=True):
                policies[m,rule].update(u)
            large=(a>0)&(b>0)&((a-b).abs()>.10)&valid
            r=records[m]
            r.update(dict(valid=valid.sum(),split=large.sum(),edge_split=(large&edge).sum(),
                          support=((a>0)&(b>0)&valid).sum()))
            for cm in (2,10):
                x,y=((q>0.)&valid&((q.double()-d).abs()<=cm*.01)for q in (a,b))
                for h,u in (("either",x|y),("seed_only",x&~y),("new_only",y&~x),("common",x&y),
                            ("recover",x&(b>0.)&~y),("forfeit",y&(a>0.)&~x)):
                    r[h+str(cm)]+=u.sum()
            for f in ("r3","r7"):
                r.update({f+"_"+key:val for key,val in possible(a,b,lines[f]).items()})
        views+=len(batch)
    regions=[dict(scene=s,width=w,reader=m,views=views,**{k:int(t)for k,t in v.items()})
             for m,v in records.items()]
    choices=[dict(scene=s,width=w,reader=m,arm=arm,views=views,**{k:int(t)for k,t in v.items()})
             for (m,arm),v in policies.items()]
    print(s,w,views,len(regions),len(choices),flush=True)
    return regions,choices


def queue():
    for a in ("real_grid","unranged"):
        assert (ROOT/f"receipts/{a}.exit").read_text().strip()=="0"
    jobs={}
    names=("layers","layer_policy")
    for s,w in CASES:
        tag=f"{s}_{w}"
        jobs[tag]=(set(),"v8_layers",[s,str(w)],[f"results/{a}_{tag}.csv"for a in names])
    run("layers",jobs,4)
    for a in names:
        save(a,[row for s,w in CASES for row in read(ROOT/f"results/{a}_{s}_{w}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,s,w=sys.argv
        assert (s,int(w))in CASES
        a,b=measure(s,int(w))
        save(f"layers_{s}_{w}",a)
        save(f"layer_policy_{s}_{w}",b)
