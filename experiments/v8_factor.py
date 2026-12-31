"""Run a calibrated camera factor through both elimination stages, keeping the sensor grid fixed."""
import os
import sys

import numpy as np
import torch

from experiments.v4_queue import ROOT,run,atomic
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_store import init,gpu,pack,store
from experiments.v8_birth_data import SCENES,source,fetch
from experiments.v8_joint_maps import MODES,SEEDS,load,require,validate_motion
from experiments.v8_admit import grade,SET
from splatgain.v8_reference_factor import factors,direct
from splatgain.v8_joint_write import moved
from splatgain.v8_write_pose import relative,pose_step,limited
from splatgain.v8_admit import accept,candidates


DEST=ROOT/"factor"
KINDS=("joint","plain","outer","pool","unpaired")
NETS=tuple((k,n) for n in SEEDS for k in KINDS)
TESTS=("geometry","photometric","wrong","muted","nobias","prior","prior_checked","stay","independent")
LABELS=("direct","direct_checked",*(f"{b}_{k}_{n}" for k,n in NETS for b in ("full","checked")),*TESTS)
assert len(LABELS)==len(set(LABELS))==41


def observations(s):
    _,c,z,k,t,_,labels=source(s)
    b=(np.arange(len(t))%2)==1 if labels is None else labels
    anchor=gpu(np.flatnonzero(~b),torch.long)
    live=gpu(np.flatnonzero(b),torch.long)
    return (gpu(t),anchor,live,gpu(z.astype("f")/5000.),gpu(c)/255.,k)


def evidence(case,stream):
    t,anchor,live,z,c,k=stream
    geom,light,counts,blocks=factors(case["pose"],t,live,anchor,z,c,k)
    return (geom,light,counts,blocks)


def admitted(case,proposal,stream):
    options=candidates(case["pose"],proposal)
    selection,_=accept(options,*stream)
    idx=selection["guard"]
    return options[torch.arange(len(idx),device=idx.device),idx],idx


def propagate(case,fields,t):
    return fields[0],torch.cat((moved(case,t)[:,:7],fields[1][:,7:]),1)


def predict(case,net,M,variant="live"):
    current=case
    if M is not None:
        p=case["packet"]
        ids=p["camera"][:,0]
        current=dict(case,packet=dict(p,reference_factor=M[ids]))
    fields,pose,_,diag=net(current,variant=variant)
    assert torch.isfinite(diag).all() and torch.isfinite(pose).all()
    return fields,pose


def execute(case,stream,values,models):
    g,p,_,_=values
    matrix=g+p
    analytic=pose_step(case["pose"],limited(direct(matrix)))
    base=(case["a"],case["b"])
    def pair(fields,pose,a,b):
        yield a,fields,pose,None
        tested,idx=admitted(case,pose,stream)
        yield b,propagate(case,fields,tested),tested,idx
    yield from pair(propagate(case,base,analytic),analytic,"direct","direct_checked")
    for kind,n in NETS:
        net=models[kind,n]
        fields,t=predict(case,net,matrix)
        if (kind,n)==("joint",11):
            retained=fields
        yield from pair(fields,t,f"full_{kind}_{n}",f"checked_{kind}_{n}")
    net=models["joint",11]
    for k,extra,variant in (("geometry",g,"live"),("photometric",p,"live"),("wrong",matrix.roll(1,0),"live"),
                            ("muted",matrix,"mute"),("nobias",matrix,"nobias")):
        fields,t=predict(case,net,extra,variant)
        yield k,fields,t,None
    yield from pair(*predict(case,net,None),"prior","prior_checked")
    yield "stay",propagate(case,retained,case["pose"]),case["pose"],None
    yield "independent",propagate(case,retained,analytic),analytic,None


@torch.inference_mode()
def build(s,publish=True):
    assert s in SCENES
    init()
    examples=fetch(s)
    stream=observations(s)
    ref=examples[0]["pose"]
    assert torch.allclose(ref,stream[0][stream[2]],atol=1.e-5,rtol=0.)
    origins={}
    info=[]
    models={(k,n):load(k,n) for k,n in NETS}
    for mode,sample in zip(MODES,examples,strict=True):
        folder=DEST/s/mode
        if publish:
            folder.mkdir(exist_ok=False,parents=True)
        poses={}
        ledger=[]
        values=evidence(sample,stream)
        geom,light,count,blocks=values
        expected=148+20*(len(sample["a"])+len(sample["b"]))
        for key,fields,t,chosen in execute(sample,stream,values,models):
            error=validate_motion(sample,t,fields[1])
            assert error<.0001
            raw=pack(*(x.cpu().numpy() for x in fields))
            assert len(raw)==expected
            if publish:
                ledger.append(store(folder,key,raw,expected))
            if mode=="natural":
                origins[key]=t
            pos,angle=relative(ref,t)
            delta,omega=relative(origins[key],t)
            step,turn=relative(sample["pose"],t)
            poses[key]=t.cpu().numpy()
            nzero=int((chosen==0).sum()) if chosen is not None else -1
            info.append(dict(scene=s,condition=mode,arm=key,cameras=len(t),rays=int(count.sum()),
                  supported=int((blocks>=12).sum()),rejected=nzero,source_max_m=error,
                  translation_mm=pos,rotation_mrad=angle,response_mm=delta,response_mrad=omega,
                  increment_mm=step,increment_mrad=turn))
        assert tuple(poses)==LABELS
        if publish:
            np.savez(folder/"trajectory.npz",**poses)
            atomic(folder/"sealed.json",ledger)
        print(s,mode,len(poses),flush=True)
    if publish:
        save("factor_"+s,info)
    return info


def queue():
    require()
    jobs={}
    for s in SCENES:
        files=[f"factor/{s}/{m}/{v}" for m in MODES for v in ("sealed.json","trajectory.npz",*(a+".bin" for a in LABELS))]
        jobs["make_"+s]=(set(),"v8_factor",["make",s],files+[f"results/factor_{s}.csv"])
    deps=set(jobs)
    for s in SCENES:
        output=[f"results/factor_score_{s}.csv"]
        if s in SET:
            output.append(f"results/factor_truth_{s}.csv")
        jobs["read_"+s]=(deps,"v8_factor",["read",s],output)
    run("factor",jobs,5)
    for tag in ("factor","factor_score","factor_truth"):
        save(tag,[r for s in (SET if tag=="factor_truth" else SCENES)for r in read(ROOT/f"results/{tag}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[2] in SCENES and sys.argv[1]=="make":
        build(sys.argv[2])
    elif sys.argv[2] in SCENES and sys.argv[1]=="read":
        grade(sys.argv[2],root=DEST,labels=LABELS,group="factor")
    else:
        raise ValueError("unknown phase")
