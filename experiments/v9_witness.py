"""Do apparent three-pixel features occur in any of the independent RGB-D writing frames?"""
from itertools import islice
import os
import sys

import numpy as np
import torch

from experiments.v4_queue import ROOT,run
from experiments.v4_sources import read,TUM
from experiments.v4_controls import save
from experiments.v5_score import probes,geometry
from experiments.v8_data import LAPS
from experiments.v8_grade import cameras
from experiments.v8_store import init,gpu,writes,parts,baseline
from experiments.v8_grid import MAIN,key,get_inputs
from experiments.v8_composite import inputs
from experiments.v8_support_field import buffers
from experiments.v8_real_grid import frames,external
from experiments.v8_unranged import external as synthetic_external
from experiments.v8_radiance import layers
from experiments.v8_ray_compare import frozen_output,READS,sealed,library
from splatgain.v9_observation import STATES,classify,neighbours,profile_hit

SYNTH={key(*x):x for x in MAIN}
CASES=(*TUM,*SYNTH,*LAPS)
MODES=("expected","band_ray")
WIDTH={"lap1":160,"lap2":160,"lap3":160}
LIMITS=(.10,.02)


def sources(s):
    if s in LAPS:
        t,k,z,rgb,groups=writes(s[-1],"dense")
        del rgb
        return t.double(),k,z,groups
    if s in SYNTH:
        t,c,z,k=get_inputs(SYNTH[s],640)
    else:
        t,c,z,k,_=frames(s,640)
    return gpu(t,torch.double),k,gpu(z.astype("i"),torch.int32),gpu(np.arange(len(t))%2,torch.long)


def maps(s):
    w=WIDTH.get(s,640)
    rep=buffers(s,w)
    result={}
    for k in ("unchanged","mass"):
        result[k]=tuple(x for x,_ in layers(rep[k]))
    if s in LAPS:
        result["dual"]=tuple(gpu(x)for x in parts(baseline(s[-1])))
        data=sealed(ROOT/"rangefit/wide"/s[-1],"extra2304")
        result["polished"]=tuple(gpu(x)for x in parts(data))
    elif s in SYNTH:
        result["go"]=synthetic_external(s,w)[0]
    else:
        from experiments.v3h_render import scene
        f,r=external(s,w,0)
        if f:
            result["go"]=scene(f)
    return result


def check(s,rows):
    by={(v["arm"],v["reader"],v["radius"]):v for v in rows if v["sample"]=="all" and v["source"]=="write" and v["cm"]==10}
    fixed=read(ROOT/"results/support_field_read.csv")
    for arm in ("unchanged","mass"):
        for reader in MODES:
            ref,=[q for q in fixed if q["scene"]==s and q["arm"]==arm and q["reader"]==reader
                  and int(q["width"])==WIDTH.get(s,640)]
            for r in (3,7):
                v=by[arm,reader,r]
                assert v["centres"]==int(ref[f"r{r}_n"]) and v["joint"]==int(ref[f"r{r}_hit"])


@torch.inference_mode()
def score(s,limit=None,publish=True):
    from experiments.v7_prior_pose import measurements
    assert s in CASES and not (publish and limit)
    init()
    source,k,depth,groups=sources(s)
    extrinsic=torch.linalg.inv(source)
    fields=maps(s)
    views=lost=0
    registry={}
    if s in LAPS:
        record,_=cameras(s[-1])
        neighbours_raw=measurements(int(s[-1]),[int(i)-j for i in record["order"][record["valid"]] for j in (1,4)])
    iterator=inputs(s,640)[2]if s in SYNTH else iter(probes(s))
    fn=library()
    for frame in islice(iterator,limit):
        ctx=geometry([frame])
        pose=frame[0]
        present=bool(torch.isfinite(gpu(pose)).all())
        assert present!=bool(ctx[-1][0])
        assert tuple(ctx[3].shape)==(1,480,640) and np.allclose(np.asarray(k),frame[3].ravel()[[0,4,2,5]],atol=1.e-5)
        target=gpu(pose if present else np.eye(4),torch.double)
        if not present:
            lost+=1
        if s in LAPS:
            assert bool(record["valid"][views])==present
            if present:
                assert np.allclose(record["baseline"][views],pose,rtol=0.,atol=1.e-8)
        selection=neighbours(target,source,groups,6)
        z=depth[selection].double()*(.001 if s in LAPS else .0002)
        transforms=extrinsic[selection]@target
        systems={"write":(transforms,z,groups[selection])}
        if s in LAPS:
            if present:
                ref=gpu(np.stack([record[key][views]for key in ("previous","earlier")]),torch.double)
                prev=gpu(np.stack([next(neighbours_raw),next(neighbours_raw)]),torch.double)
                systems["adjacent"]=(torch.linalg.inv(ref)@target,(prev*1000.).round()*.001,groups.new_tensor([0,1]))
            else:
                systems["adjacent"]=systems["write"]
        rendered={}
        for a,g in fields.items():
            value,_,_=frozen_output(g,ctx,fn)
            for m in MODES:
                rendered[a,m]=value[...,READS.index(m)].double()
        for radius in (3,7):
            triples=ctx[6]["r"+str(radius)]
            n=triples[2]
            success={(a,m):profile_hit(x,triples)for (a,m),x in rendered.items()}
            for sampler,(v,d,l)in systems.items():
                for tol in LIMITS:
                    state=classify(triples,k,(480,640),v,d,l,limit=tol,absent=not present)
                    assert len(state)==n
                    # No per-frame coordinates, IDs or observations are published.
                    powers=torch.arange(len(STATES),device=state.device)
                    membership=(state[:,None]==powers[None]).float()
                    counts=membership.sum(0).double()
                    packed=torch.cat(list(success.values()),1).float()
                    sums=(membership.T@packed).double().reshape(len(STATES),len(success),4)
                    tag=sampler,int(round(100*tol)),radius
                    value=torch.cat([counts[:,None],sums.flatten(1)],1)
                    if tag not in registry:
                        registry[tag]=torch.zeros_like(value)
                    registry[tag]+=value
        views+=1
    if s in LAPS and not limit:
        assert next(neighbours_raw,None)is None and views==len(record["order"])
    rows=[]
    keys=list(success)
    names=("centre","flanks","depths","joint")
    for (sampler,cm,r),v in registry.items():
        for code,record in zip((*STATES,"all"),[*v,v.sum(0)],strict=True):
            for i,(a,m)in enumerate(keys):
                rows.append(dict(scene=s,source=sampler,cm=cm,radius=r,sample=code,arm=a,reader=m,
                       views=views,lost=lost,centres=int(record[0]),
                       **dict(zip(names,[int(x)for x in record[1+4*i:5+4*i]],strict=True))))
    if not limit:
        check(s,rows)
    if publish:
        save("v9_observed_"+s,rows)
    print(s,views,len(rows),flush=True)
    return rows


def queue():
    for a in ("support_field","address_sizes"):
        assert (ROOT/f"receipts/{a}.exit").read_text().strip()=="0"
    jobs={s:(set(),"v9_witness",[s],[f"results/v9_observed_{s}.csv"])for s in CASES}
    run("v9_observed",jobs,4)
    save("v9_observed",[r for s in CASES for r in read(ROOT/f"results/v9_observed_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    score(sys.argv[1])if len(sys.argv)==2 else queue()
