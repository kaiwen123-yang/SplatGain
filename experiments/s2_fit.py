"""Leave rooms out, then seal the two transfer rooms with the same four-room fit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_inputs import OUT,FOLDS,write
from splatgain.birth import MENU
from splatgain.cohort import CohortModel,choose,rule,update

SEEDS = (11,29,47)
KINDS = ("mlp","attention","coupled")
STEPS = 64
BATCH = 8


def data_for(folder,names):
    data = {}
    for name in names:
        with np.load(folder/(name+".npz"),allow_pickle=False) as f:
            data[name] = dict(f)
    return data


def training(data,names,weighted):
    if not names or not set(names)<=set(FOLDS):
        raise ValueError("non-training room")
    x = np.concatenate([data[n]["features"][:-1] for n in names])
    c = np.concatenate([data[n]["counts"][:-1] for n in names])
    y = np.concatenate([data[n]["targets"] for n in names])
    if len(y)!=len(x) or y.shape[2:]!=(2,6,4):
        raise ValueError("target length")
    start = 2 if weighted else 0
    return tuple(torch.from_numpy(a) for a in (x,c,y[...,start:start+2].mean(2)))


def actions(score,c):
    return ["".join(map(str,row)) for row in choose(score,c).cpu().tolist()]


@torch.no_grad()
def prediction(model,x,c):
    out = model(x,c)
    return actions(out[...,0]-out[...,1],c)


def seal(events,x,counts):
    """Derive negative controls and a conservative veto without any held-out data."""
    support = x[...,1].sum(2)/x[...,0].sum(2).clamp_min(1.)
    counts_by_action = x[...,6:].unflatten(-1,(6,8)).sum(2)
    # Require measured support, net positive paired gain and no extra missing rays.
    ok = (support[...,None]>=.35)&(counts_by_action[...,2]>counts_by_action[...,3])
    ok &= (counts_by_action[...,7]<=counts_by_action[...,6])
    ok = torch.cat((torch.ones_like(ok[...,:1]),ok),2)
    for i,e in enumerate(events):
        choices = e["choices"]
        for k,v in (("rotate",3),("wide",6)):
            choices[k] = "".join(str(v if a else 0) for a in (counts[i]>0).tolist())
        for s in SEEDS:
            ids = torch.tensor([int(z) for z in choices[f"coupled_joint_{s}"]])
            accepted = ok[i].gather(1,ids[:,None]).squeeze(1)
            choices[f"veto_{s}"] = "".join(map(str,ids.masked_fill(~accepted,0).tolist()))


def fit(kind,seed,train,steps=STEPS):
    torch.manual_seed(seed)
    m = CohortModel(kind)
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(seed+700)
    trace = []
    for step in range(steps):
        ids = torch.randint(len(train[0]),(BATCH,),generator=rng)
        loss,norm = update(m,opt,[a[ids] for a in train])
        if step in (0,steps//2,steps-1):
            trace.append([step+1,float(loss),float(norm)])
    return m.eval(),trace


def job(args):
    folder,targets,kind,weighted,seed = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train_names = [k for k in FOLDS if k not in targets]
    data = data_for(folder,train_names)
    train = training(data,train_names,weighted)
    model,trace = fit(kind,seed,train)
    tag = kind+("_joint_" if weighted else "_raw_")+str(seed)
    output = {}
    for key in targets:
        with np.load(folder/(key+".npz"),allow_pickle=False) as test:
            x,c = (torch.from_numpy(test[n]) for n in ("features","counts"))
        r = {tag:prediction(model,x,c)}
        if kind=="coupled" and weighted:
            masked,wrong = x.clone(),x.clone()
            masked[:,:,:2] = 0
            wrong[:,:,:2] = x[:,:,:2].roll(19,1)
            r["masked_"+str(seed)] = prediction(model,masked,c)
            r["wrong_"+str(seed)] = prediction(model,wrong,c)
        output[key] = r
    evidence = dict(train=train_names,prefixes=len(train[0]),name=tag,trace=trace,
        params=sum(v.numel() for v in model.parameters()),
        weights=sha256(b"".join(a.numpy().tobytes() for a in model.state_dict().values())).hexdigest())
    return targets,output,evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    if a.output.exists():
        parser.error("choose a new output")
    groups = [(n,) for n in FOLDS]+[("meeting","office")]
    jobs = [(a.folder,t,k,w,s) for t in groups for k in KINDS for w in (False,True) for s in SEEDS]
    refs = json.loads((OUT/"maps.json").read_bytes())["clips"]
    clips = {}
    torch.set_num_threads(1)
    for name in (*FOLDS,"meeting","office"):
        with np.load(a.folder/(name+".npz"),allow_pickle=False) as d:
            x,c = (torch.from_numpy(d[k]) for k in ("features","counts"))
            if str(d["manifest"])!=refs[name]["manifest"] or ("targets" in d)!=(name in FOLDS):
                raise ValueError("split drift")
            geom = actions(rule(x),c)
            events = [dict(after=3*(j+1),cohort_hash=str(d["identities"][j]),
                           n=int(c[j].sum()),choices=dict(geometry=v)) for j,v in enumerate(geom)]
            clips[name] = dict(manifest=str(d["manifest"]),inputs=sha256(
                x.numpy().tobytes()+c.numpy().tobytes()).hexdigest(),events=events)
    fits = []
    with ProcessPoolExecutor(a.workers) as pool:
        for targets,r,report in pool.map(job,jobs):
            for name in targets:
                for label,seq in r[name].items():
                    for event,choice in zip(clips[name]["events"],seq,strict=True):
                        event["choices"][label] = choice
            fits.append(dict(targets=targets,**report))
            if len(fits)%18==0:
                print(len(fits),targets,flush=True)
    for key,d in clips.items():
        with np.load(a.folder/(key+".npz"),allow_pickle=False) as source:
            seal(d["events"],torch.from_numpy(source["features"]),torch.from_numpy(source["counts"]))
    write(a.output,dict(scope="CPU mechanistic pilot only. Map-only decisions locked before scoring.",
          menu=MENU,seeds=SEEDS,steps=STEPS,batch=BATCH,torch=str(torch.__version__),fits=fits,clips=clips))


if __name__=="__main__":
    main()
