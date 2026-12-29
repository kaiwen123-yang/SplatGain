"""Frozen network interventions. No sensor or plate from the external 11-object panel."""
from contextlib import nullcontext
import os
import sys
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from experiments.v7_map import ROOT,run,read,emit
from experiments.v7_owner import VALID,KINDS,SEEDS,restore,verify
from experiments.v7_windows import block,WINDOWS

MODES=("live","mute","permute","nocross","uniform","noimage","nopatch","nofront",
       "noview","swap","nophase","flatattention")
MODELS=(*KINDS,"local")


def mean_attention(query,key,value,*args,**kwargs):
    # Same frozen V projection; the learned query/key distribution is replaced only in this call.
    return value.mean(-2,keepdim=True).expand(-1,-1,query.size(-2),-1)


def conditions(b,mode):
    v="live"
    if mode in ("mute","permute","nocross","uniform","noimage"):
        v=mode
    elif mode in ("nopatch","nofront","nophase"):
        z=b["image"].clone()
        if mode=="nopatch":
            z[...,32:56]=0.
        elif mode=="nofront":
            z[...,:32]=0.
        else:
            z[...,56:]=0.
        b=dict(b,image=z)
    elif mode=="noview":
        b=dict(b,views=b["views"]*0.)
    elif mode=="swap":
        b=dict(b,id=b["id"].roll(31,1))
    ctx=patch.object(F,"scaled_dot_product_attention",mean_attention)if mode=="flatattention"else nullcontext()
    return b,v,ctx


def ap(x,y):
    # Sort by score, evaluate the last item of each tie. Never use row order to split equal values.
    order=np.argsort(-x,kind="stable")
    x=x[order]
    y=y[order].astype("i8")
    if not len(y)or y.sum()==0:
        return -1.
    ends=np.flatnonzero(np.r_[np.diff(x)!=0,True])
    tp=np.cumsum(y,dtype=np.float64)[ends]
    return float((np.diff(np.r_[0.,tp])*tp/(ends+1)).sum()/y.sum())


def report(rows,reference=None):
    x,y,output,target,gate,score,pose,group=[torch.cat(v,0).cpu().numpy()for v in zip(*rows)]
    labels=target>=0
    active=y>=0
    match=(y==1)
    classes=np.bincount((4*target[labels]+output[labels]).astype(int),minlength=16)
    counts=classes.reshape(4,4)
    recalls=[t[i]/sum(t)for i,t in enumerate(counts)if sum(t)]
    result=dict(n=len(y),support=int(active.sum()),examples=int(match.sum()),eligible=int(labels.sum()),
          cause_macro=np.mean(recalls),avg_precision=ap(x[active],match[active]),
          quality_ap=ap(score[active],match[active]),shared=int((group>.5).sum()),
          multi=int(((group>.5)&active).sum()),positive_multi=int(((group>.5)&match).sum()),
          role_shift=0.,opening_shift=0.,score_shift=0.,opened=int(gate.sum()),x_mm=float(pose.mean()),
          address_ap=ap(x[active&(group>.5)],match[active&(group>.5)]),
          unique_ap=ap(x[active&(group<=.5)],match[active&(group<=.5)]))
    for k,r in enumerate((.25,.5,.75)):
        pred=(x>r)&active
        result.update({f"tp{k}":int((match&pred).sum()),f"fp{k}":int((~match&pred).sum()),
                       f"fn{k}":int((match&~pred).sum()),f"tn{k}":int((active&~match&~pred).sum())})
    if reference is not None:
        old,flag,prob=reference
        result.update(role_shift=float((flag[labels]!=output[labels]).mean()),
            opening_shift=float(np.abs(old[active]-x[active]).mean()),score_shift=float(np.abs(prob[active]-score[active]).mean()))
    return result,(x,output,score)


def totals(b,y,r):
    f,n=b["id"].shape
    ids=b["id"]
    ok=b["match"]
    fixed=torch.arange(f,device=ids.device)[:,None]*ids.numel()+ids
    address=torch.unique(fixed[ok])%ids.numel()
    support=torch.bincount(address,minlength=ids.numel())[ids]
    shared=(support>=2)&ok
    target=torch.where(y["identifiable"],y["open"].long(),-1)
    scores=.52*r["open"].sigmoid()+.23*r["support"].sigmoid()+.15*r["prob"][...,2]+.10*torch.sigmoid(r["utility"][...,1]*3.)
    scores=scores*(1.-.64*r["opacity"].sigmoid())
    flags=(scores>.60)&(b["proposal"][...,8]>.5)
    move=20.*(2.5*torch.tanh(r["x"][:,0:3]/2.5)).norm(dim=-1)
    result=[r["open"].sigmoid(),target,r["prob"].argmax(-1),y["cause"],flags,scores,
            move,shared]
    return tuple(t.reshape(-1)for t in result)


@torch.inference_mode()
def one(j,kind):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.11)
    net,h=restore(kind,j)
    table=[]
    if kind=="local":
        modes=("live","nopatch","nofront","noview","nophase")
    elif kind in ("joint","outer"):
        modes=MODES
    elif kind in ("independent","disordered"):
        modes=("live","mute","flatattention")
    else:
        modes=MODES[:-1]
    for s in VALID:
        originals=None
        items=[block(s,"real",i,True)for i in range(WINDOWS)]
        for flag in modes:
            summaries=[]
            for b,y in items:
                q,mode,ctx=conditions(b,flag)
                with ctx,torch.autocast("cuda",dtype=torch.bfloat16):
                    pred=net(q,mode)
                summaries.append(totals(b,y,pred))
            rec,current=report(summaries,originals)
            if flag=="live":
                originals=current
            table.append(dict(kind=kind,seed=j,scene=s,arm=flag,model=h,**rec))
            print(s,kind,flag,round(rec["avg_precision"],4),round(rec["cause_macro"],4))
        del items
    emit.save(f"intervene_{j}_{kind}",table)


if __name__=="__main__":
    os.umask(0o077)
    j=int(sys.argv[1])
    assert j in SEEDS
    if len(sys.argv)>2:
        one(j,sys.argv[2])
    else:
        for kind in MODELS:
            verify(kind,j)
        run(f"intervene_{j}",{kind:(set(),"v7_intervene",[str(j),kind],[f"results/intervene_{j}_{kind}.csv"])
              for kind in MODELS},2)
        emit.save(f"intervene_{j}",[r for k in MODELS for r in read(ROOT/"results"/f"intervene_{j}_{k}.csv")])
