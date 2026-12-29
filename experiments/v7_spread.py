"""Equal 24 optimizer steps, 72 camera visits per fit. Change their temporal coverage, not the endpoint."""
import os
import sys
import numpy as np
import torch
from experiments.v7_map import ROOT,source,setup,score,Seal,read,run,emit,MODES
from experiments.v7_return_watch import donors,tint,observe as record
from experiments.v7_real_packets import split,selection
from experiments.v7_return_quality import readout
from experiments.v7_finish_field import focus,replace
from experiments.v7_spread_check import STAGE,ARMS,SCENES
from splatgain.v7_fused import observe
from splatgain.v7_moments import change
from splatgain.v7_supported_fit import fit
from splatgain.v7_keep_old import price,restore
from splatgain.v5_wire import encode,decode


def choices(fold):
    small=selection(fold)
    out=[]
    for i in (0,1):
        pos=np.flatnonzero(fold==i)
        assert len(pos)>=36
        out.extend(pos[np.linspace(0,len(pos)-1,36).round().astype(int)])
    wide=np.sort(np.array(out))
    assert len(np.unique(wide))==72 and len(small)==18
    held=np.ones(len(fold),dtype=bool)
    held[wide]=False
    held[small]=False
    assert all((held&(fold==i)).any()for i in (0,1))
    return wide,small,held


def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.165)
    c,z,k,T,_=source(s,m)
    fold=split(s,len(T))
    wide,small,held=choices(fold)
    data=donors(s,m)
    start=data["joint_empty"]
    g=torch.tensor(decode(start),device="cuda")
    before=g.new_tensor(decode(data["joint_tight"]))
    reference=g.new_tensor(decode(readout(s,m,"initial")))
    d=torch.tensor(z.astype("f")/5000.,device=g.device)
    rgb=torch.tensor(np.ascontiguousarray(c),device=g.device)
    ev,aux=observe(rgb,d,k,T,reference,batch=3,compact=True)
    hints=ev[wide].float()
    del ev,aux,reference
    train=fit(before,g,rgb[wide].float()/255.,d[wide],k,T[wide],hints,(24,48),preserve=True)
    step,current,loss=next(train)
    assert step==24 and torch.isfinite(current).all()
    train.close()
    data["spread"]=encode(current.cpu().numpy())
    with torch.no_grad():
        after=g.new_tensor(decode(data["spread"]))
        keep,_=focus(after,k,T[wide],hints)
        data["expand"]=replace(data["spread"],change(after,keep,2,"two"))
        data["tint"]=tint(start,data["spread"])
        # These remaining writes are not used in either Adam schedule. They can
        # only select the separate guarded variants. Do not call this a test split.
        null=g.new_zeros(1,1,1,14).expand(int(held.sum()),*d.shape[1:],14)
        votes=price(g,after,k,T[held],d[held],null)
        gain=votes[...,1]+.3*votes[...,3]
        harm=votes[...,0]+.3*votes[...,2]
        weight=((gain+.05)/(gain+3.*harm+.05)).amin(0)
        weight*=((gain>=harm).all(0)&(gain.sum(0)>.05)&(gain.sum(0)>2.*harm.sum(0)))
        data["guard"]=encode(restore(g,after,weight).cpu().numpy())
        data["light"]=encode(restore(g,after,.25*weight).cpu().numpy())
        data["half"]=encode(restore(g,after,weight.new_full(weight.shape,.5)).cpu().numpy())
        sink=Seal(STAGE,s,m)
        rows=[]
        for name in ARMS:
            raw=data[name]
            sink.put(name,raw)
            # "rest" in this helper is the complement of the supplied selection.
            report=record(name,d.new_tensor(decode(raw)),k,T,d,rgb,~held)
            for q in report:
                q["part"]="outside"if q["part"]=="rest"else "union"
                rows.append(dict(scene=s,mode=m,small=len(small),wide=len(wide),intersection=len(np.intersect1d(small,wide)),
                          gradient_steps=step,**q))
        sink.finish(ARMS)
        emit.save(f"{STAGE}_write_{m}_{s}",rows)
    print(s,m,len(T),len(wide),int(held.sum()),loss,torch.cuda.max_memory_allocated(),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        job,s,m=sys.argv[1:]
        assert s in SCENES and m in MODES and job in ("build","score")
        if job=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        for job,sub in (("build","write"),("score","read")):
            tasks={}
            for m in MODES:
                for s in SCENES:
                    files=[f"{STAGE}/{m}/maps/{s}/sealed.json",f"results/{STAGE}_write_{m}_{s}.csv"]if job=="build"else [
                           f"{STAGE}/{m}/results/panel_{s}.csv"]
                    tasks[m+"_"+s]=(set(),"v7_spread",[job,s,m],files)
            run(STAGE+"_"+job,tasks,2 if job=="build"else 3)
            if job=="build":
                emit.save(STAGE+"_write",[q for m in MODES for s in SCENES for q in read(ROOT/f"results/{STAGE}_write_{m}_{s}.csv")])
            else:
                emit.save(STAGE+"_read",[dict(mode=m,**q)for m in MODES for s in SCENES
                          for q in read(ROOT/STAGE/m/f"results/panel_{s}.csv")])
