"""Oracle post-seal camera sensitivity on old dev data only. Never changes the official evaluation."""
import os
import sys
import torch
import numpy as np
from experiments.v7_map import ROOT,source,read,run,emit,setup,MODES
from experiments.v7_partition import PROBES
from experiments.v7_barrier import previous
from experiments.v7_visits import split
from experiments.v7_ambiguity import classify
from experiments.v5_summary import verify_group
from experiments import v5_score as scoring
from splatgain.v7_alignment_probe import apply,nearest,estimate,support
from splatgain.v7_observe import render

MODES_POSE=("identity","first","second","coupled","reverse","shuffle")
FIELDS=("protected","joint_11")
STAGE="camera_probe"
KEYS=("valid","ok10","miss","near","far","ok2","heal","harm")
SUPPORT=("observed","match3","match10","before","behind")
BATCH=6


def grid(h,w,offset,device):
    p=torch.arange(h*w,device=device).reshape(h,w)
    return p[offset::16,offset::16].flatten()


def local(d,K,idx):
    z=d.flatten(1)[:,idx].float()
    x=idx%d.size(-1)
    y=idx//d.size(-1)
    return torch.stack([z*(x-K[:,None,0,2])/K[:,None,0,0],z*(y-K[:,None,1,2])/K[:,None,1,1],z],-1)


def score(g,inverse,K,d,good,mask,lost,initial):
    # Recompute visibility and ordinary expected depth for each new camera, not a shifted rendered image.
    cov=K[0].clone()
    assert torch.allclose(K,cov.expand_as(K))
    cov[:2,2]+=.5
    img,alpha,_=render(g,inverse,cov,*d.shape[1:])
    z=torch.where(alpha[...,0]>=.5,img[...,3],0.).double()
    z[lost]=0.
    every=classify(z,good,d)
    whole=every.sum((0,1,2))
    state=every.flatten(1,2)[:,mask]
    correct=state[...,1]
    base=initial if initial is not None else correct
    fine=((z-d).abs()<=.02)&good&(z>0)
    add=torch.stack([fine.flatten(1)[:,mask],correct&~base,base&~correct],-1)
    return torch.cat([state,add],-1).sum((0,1)),correct,whole


@torch.inference_mode()
def evaluate(s,m):
    assert s in PROBES and m in MODES
    setup()
    torch.cuda.set_per_process_memory_fraction(.066)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    c,z,k,T,_=source(s,m)
    src=scoring.device(T.astype("f"))
    depth=scoring.device(z.astype("f")/5000.)
    labels=scoring.device(split(s,len(T)))
    fields={a:scoring.device(previous(s,m,"route_eval",a)[0])for a in FIELDS}
    totals={(a,u):depth.new_zeros(len(KEYS),dtype=torch.long)for a in FIELDS for u in MODES_POSE}
    observations={u:depth.new_zeros(2,len(SUPPORT),dtype=torch.long)for u in MODES_POSE}
    sizes={u:depth.new_zeros(3,dtype=torch.double)for u in MODES_POSE}
    original={a:depth.new_zeros(5,dtype=torch.long)for a in FIELDS}
    count=missing=0
    def flush(batch):
        nonlocal count,missing
        native=np.stack([v[0]if np.isfinite(v[0]).all()else np.eye(4)for v in batch])
        U=scoring.device(native.astype("f"))
        lost=scoring.device(np.array([not np.isfinite(v[0]).all()for v in batch]))
        d=scoring.device(np.stack([v[2]for v in batch]).astype("d"))
        K=scoring.device(np.stack([v[3]for v in batch]).astype("f"))
        good=scoring.device(np.stack([v[4][0]for v in batch]))
        count+=len(batch)
        missing+=int(lost.sum())
        fit,test=[grid(*d.shape[1:],i,d.device)for i in (3,11)]
        train=local(d,K,fit)
        unseen=local(d,K,test)
        fit_mask=good.flatten(1)[:,fit]&~lost[:,None]
        test_mask=good.flatten(1)[:,test]&~lost[:,None]
        groups=[nearest(src,U,labels,i)for i in (0,1)]
        movements=[estimate(U,train,fit_mask,src,k,depth,sides) for sides in (*groups,torch.cat(groups,-1))]
        a,b,t=movements
        delta=(torch.zeros_like(t),a,b,t,-t,t.roll(1,0))
        correct={a:None for a in fields}
        for name,v in zip(MODES_POSE,delta,strict=True):
            v=v*(~lost)[:,None]
            Q=apply(U,v)
            # Match the original evaluator's CPU inverse before FP32 rasterization.
            exact=native if name=="identity"else apply(scoring.device(native.astype("d")),v.double()).cpu().numpy()
            inverse=scoring.device(np.linalg.inv(exact).astype("f"))
            shift=v[:,:3].norm(dim=-1)
            angle=v[:,3:].norm(dim=-1)
            sizes[name]+=torch.stack([shift.sum(),angle.sum(),((shift+angle)>1.e-6).sum()])
            for j,group in enumerate(groups):
                observations[name][j]+=support(Q,unseen,test_mask,src,k,depth,group).sum(0)
            for tag,g in fields.items():
                values,mask,all_pixels=score(g,inverse,K,d,good,test,lost,correct[tag])
                if name=="identity":
                    correct[tag]=mask
                    original[tag]+=all_pixels
                totals[tag,name]+=values
    pending=[]
    for item in scoring.probes(s):
        pending.append(item)
        if len(pending)==BATCH:
            flush(pending)
            pending.clear()
    if pending:
        flush(pending)
    rows=[]
    for a in FIELDS:
        rec,=[r for r in read(ROOT/"route_eval"/m/"results"/f"panel_{s}.csv")if r["arm"]==a]
        assert int(rec["views"])==count and int(rec["lost"])==missing
        assert original[a].tolist()==[int(rec[t])for t in ("valid","ok10","miss","close","distant")],(s,m,a,original[a].tolist())
        for mode in MODES_POSE:
            trans,rot,touched=sizes[mode].tolist()
            row=dict(scene=s,start=m,arm=a,pose=mode,views=count,lost=missing,moved=int(touched),
                     mean_mm=1000*trans/(count-missing),mean_mrad=1000*rot/(count-missing))
            row.update(dict(zip(KEYS,totals[a,mode].tolist(),strict=True)))
            for j,part in enumerate(observations[mode].tolist()):
                row.update({f"group{j}_{name}":v for name,v in zip(SUPPORT,part,strict=True)})
            rows.append(row)
    emit.save(f"{STAGE}_{m}_{s}",rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        evaluate(*sys.argv[1:])
    else:
        verify_group(ROOT,"aligned_rays",18)
        tasks={m+"_"+s:(set(),"v7_alignment",[s,m],[f"results/{STAGE}_{m}_{s}.csv"])
                         for m in MODES for s in PROBES}
        run(STAGE,tasks,2)
        emit.save(STAGE,[t for m in MODES for s in PROBES for t in read(ROOT/f"results/{STAGE}_{m}_{s}.csv")])
