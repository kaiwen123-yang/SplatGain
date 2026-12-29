"""Intervene on internal messages while holding all physical input features and trained weights fixed."""
from unittest.mock import patch
import os
import sys
import torch
from experiments.v7_aperture_fit import setup,ROOT,VALID,emit,run,sha,read,SEEDS
from experiments.v7_feedback_grid import CASES,INPUT,MODEL,FRAMES
from experiments.v5_summary import verify_group
from splatgain.v7_aperture_net import labels


def modules(family):
    if family=="K":
        from experiments import v7_aperture_fit as study
        from splatgain import v7_aperture_net as learner
    else:
        from experiments import v7_observed_fit as study
        from splatgain import v7_observed_net as learner
    return study,learner


def pack(study,s,v):
    pairs=[study.window(s,v,i,(i//3)%3)for i in FRAMES]
    def merge(arrays):
        return {k:torch.cat([a[k]for a in arrays])for k in arrays[0]}
    b,y=zip(*pairs)
    return merge(b),merge(y)


def trial(learner,net,b,method):
    original=learner.solve
    steps=[]
    expected=1 if net.external else 2
    def replace(raw,terms,option):
        first=not steps and not net.external
        if first and method in ("camera","previous","insert"):
            terms=dict(terms)
            terms[method]=torch.zeros_like(terms[method])
        state=original(raw,terms,option)
        if first:
            if method=="move":
                state["message"]=state["message"].roll(1,0).roll(17,2)
            if method=="physical":
                # Remove only camera, optical and predictive components. Preserve
                # the learned cause and layer logits passed beside them.
                msg=state["message"].clone()
                msg[...,:21]=0.
                state["message"]=msg
        elif method=="final":
            state["message"]=torch.zeros_like(state["message"])
        steps.append(state["message"])
        return state
    flag={"mute":"mute","uniform":"uniform","tracks":"no_tracks"}.get(method,"live")
    with patch.object(learner,"solve",replace),torch.autocast("cuda",dtype=torch.bfloat16):
        result=net(b,flag)
    assert len(steps)==expected-int(method=="mute")
    result["middle"]=steps[0]if len(steps)>1 else steps[0]*0.
    return result


def stats(q,y,v,base):
    role,valid=labels(y,v)
    goal=y["pose"].float()*(v=="mixed")
    freq={}
    def add(k,value):
        freq[k]=value
    for key,truth,usable,size in (("layer",y["label"].long(),y["label"]>=0,3),("cause",role,valid,4)):
        a=q[key].float()
        b=base[key].float()
        pred=a.argmax(-1)
        p=a.softmax(-1)
        t=b.softmax(-1)
        delta=(p-t).abs().sum(-1)*.5
        correct=pred==truth
        support=p.gather(-1,truth.clamp_min(0)[...,None]).squeeze(-1)
        add(key+"_valid",usable.sum().double())
        add(key+"_flips",((pred!=b.argmax(-1))&usable).sum().double())
        add(key+"_tv",(delta*usable).double().sum())
        add(key+"_nll",(-support.clamp_min(1.e-12).log()*usable).double().sum())
        for i in range(size):
            mask=usable&(truth==i)
            add(key+"_n"+str(i),mask.sum().double())
            add(key+"_hit"+str(i),(mask&correct).sum().double())
    add("pose_mm",10.*(q["pose"][:,:3]-goal[:,:3]).norm(dim=-1).double().mean())
    add("pose_mrad",5.*(q["pose"][:,3:]-goal[:,3:]).norm(dim=-1).double().mean())
    for key in ("prior","middle","old","birth","pose","updated"):
        a=q[key].float();b=base[key].float()
        add(key+"_size",a.square().double().mean().sqrt())
        add(key+"_change",(a-b).square().double().mean().sqrt())
    data=torch.stack(list(freq.values()))
    assert data.isfinite().all()
    return dict(zip(freq,data.tolist(),strict=True))


@torch.inference_mode()
def inspect(family,j,s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.043)
    module,learner=modules(family)
    rows=[]
    cache={v:pack(module,s,v)for v in INPUT}
    for kind,methods in CASES.items():
        net,h=module.restore(kind,j)
        for v,(b,y)in cache.items():
            for method in methods:
                result=trial(learner,net,b,method)
                if method=="live":
                    baseline=result
                detail=stats(result,y,v,baseline)
                rows.append(dict(family=family,scene=s,seed=j,kind=kind,model=h,variant=v,method=method,**detail))
                del result
            del baseline
        del net
    emit.save(f"feedback_{family.lower()}_{j}_{s}",rows)


def queue(family,j):
    prefix="aperture"if family=="K"else "observed"
    verify_group(ROOT,prefix+f"_fit_{j}",5)
    stage=f"feedback_{family.lower()}_{j}"
    tasks={s:(set(),"v7_feedback",[family,str(j),s],[f"results/{stage}_{s}.csv"])for s in VALID}
    run(stage,tasks,1)
    emit.save(stage,[r for s in VALID for r in read(ROOT/f"results/{stage}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    family,j=sys.argv[1],int(sys.argv[2])
    assert family in MODEL and j in SEEDS
    if len(sys.argv)==4:
        assert sys.argv[3]in VALID
        inspect(family,j,sys.argv[3])
    else:
        queue(family,j)
