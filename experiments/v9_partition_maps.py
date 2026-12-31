"""Independent Gaussian files for the shared camera posterior and matched interventions."""
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
import os
import sys

import torch
from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_sources import read
from experiments.v8_store import init,gpu
from experiments.v9_options import checked,CASES
from experiments.v9_partition_train import load,TYPES,SEEDS
from experiments.v9_render import image_score,formatted
from experiments.v9_strips import (SYNTH,LAPS,inputs,geometry,probes,sealed_field,layers,
                                    baseline,library,counts)
from experiments.v9_peaks import LIB,kernel,separate,rule
from splatgain.v9_partition import pack,partition,decide,HYP
from splatgain.v5_wire import encode,decode

HOME=ROOT/"v9/committed"
STATIC=("empty","incumbent","incoming","adjusted","analytic","stationary")
TEST=("mute","reverse","exchange","zero","wrong","no_adjust","equal")
ARMS=(*STATIC,*(f"{kind}_{seed}"for seed in SEEDS for kind in (*TYPES,*TEST)))
READS={"core":.70,"tight":.84}


def for_count(choice,number):
    _,turn,score,alt=choice
    ids=score.argsort(descending=True,stable=True)[:number]
    active=torch.zeros_like(alt)
    active[ids]=alt[ids]
    return active,turn,score,alt


def decisions(buf,models):
    packet=pack(buf)
    valid=buf["valid"]
    z=torch.zeros(len(valid),device=valid.device,dtype=torch.long)
    v,h,b=valid.long().unbind(1)
    yield "empty",(z,z,None,None)
    yield "incumbent",(v,z,None,None)
    yield "incoming",(2*h,z,None,None)
    yield "adjusted",(torch.where(b>0,3,torch.maximum(v,2*h)),z,None,None)
    analytic=partition(packet["initial"],packet["valid"])
    direct=decide(analytic,packet)
    yield "analytic",direct
    yield "stationary",decide(analytic,packet,variant="zero")
    for seed,kind,net in models:
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            answer=net(packet)[1]
        main=decide(answer,packet)
        yield f"{kind}_{seed}",main
        if kind!="conditional":
            continue
        for variant in TEST:
            if variant=="equal":
                choice=for_count(direct,int((main[0]!=0).sum()))
            elif variant in ("wrong","zero","no_adjust"):
                choice=decide(answer,packet,variant=variant)
            else:
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                    state=net(packet,variant=variant)[1]
                choice=decide(state,packet)
            yield f"{variant}_{seed}",choice


def selected(buf,answer):
    action,turn,_,_=answer
    valid=buf["valid"]
    assert ((action==0)|valid.gather(1,(action-1).clamp_min(0)[:,None]).flatten()).all()
    bank=buf["bank"]
    owner=buf["owner"]
    assert (turn>=0).all() and (turn<HYP).all()
    lo=torch.full_like(owner,HYP).new_full((int(owner.max())+1,),HYP)
    lo.scatter_reduce_(0,owner,turn,"amin")
    assert torch.equal(lo[owner],turn)
    pick=(action-1).clamp_min(0)
    g=bank[torch.arange(len(bank),device=bank.device),turn,pick].clone()
    g[action==0]=bank[action==0,0,0]
    g[action==0,10]=0.
    # Same two silent bound points protect inactive sites from a change of quantization grid.
    anchors=g[:1].repeat(2,1)
    anchors[0,:3]=bank[...,:3].reshape(-1,3).amin(0)
    anchors[1,:3]=bank[...,:3].reshape(-1,3).amax(0)
    anchors[:,10]=0.
    field=encode(torch.cat((g,anchors),0).cpu().numpy())
    assert len(field)==72+20*(len(bank)+2)
    live=action!=0
    assert int((decode(field)[:,10]>0).sum())==int(live.sum())
    q=dict(slots=len(bank),size=len(field),active=int(live.sum()),retained=int((action==1).sum()),
           new=int((action==2).sum()),adjusted=int((action==3).sum()),paired=int(valid[:,2].sum()),
           removed=int(((action==0)&valid[:,0]).sum()),turns=int(((turn>0)&(action>1)).sum()),
           rotated=len(owner[(turn>0)&(action>1)].unique()))
    return field,q


def generate():
    for seed in SEEDS:
        for kind in TYPES:
            yield seed,kind,load(kind,seed)


@torch.inference_mode()
def build(s,publish=True,models=None):
    init()
    buf=checked(s)
    directory=HOME/s
    if publish:
        assert models is None and s in CASES
        directory.mkdir(exist_ok=False,parents=True)
    records={}
    data={}
    comparisons={}
    canonical={}
    reference=sealed_field(s)
    for k,answer in decisions(buf,generate()if models is None else models):
        raw,counts0=selected(buf,answer)
        if k.startswith("conditional_"):
            comparisons[k.split("_")[-1]]=answer
        ref=comparisons.get(k.split("_")[-1],answer)
        diff=(ref[0]!=answer[0])
        shift=(ref[0]>1)&(answer[0]>1)&(ref[1]!=answer[1])
        if answer[2]is not None and ref[2]is not None:
            delta=(ref[2]-answer[2]).abs()
            mean=float(delta.mean())
            peak=float(delta.max())
        else:
            mean=peak=0.
        row=dict(scene=s,arm=k,base_bytes=len(reference),**counts0,changed=int(diff.sum()),
                 either=int((diff|shift).sum()),mean_logit=mean,peak_logit=peak)
        data[k]=raw
        if publish:
            path=directory/(k+".bin")
            digest=sha256(raw).hexdigest()
            if digest in canonical:
                os.link(canonical[digest],path)
            else:
                with path.open("xb")as f:
                    f.write(raw)
                canonical[digest]=path
            assert path.read_bytes()==raw
            records[k]=dict(field=digest,size=len(raw))
        comparisons["report_"+k]=row
    if publish:
        assert set(records)==set(ARMS)
        atomic(directory/"record.json",dict(base=sha256(reference).hexdigest(),entries=records))
        save("v9_partition_write_"+s,[comparisons["report_"+k]for k in ARMS])
    print("stored",s,len(data),len(canonical),flush=True)
    return data


def fields(s,ref):
    directory=HOME/s
    metadata=json.loads((directory/"record.json").read_text())
    assert set(metadata["entries"])==set(ARMS)and metadata["base"]==sha256(ref).hexdigest()
    result={}
    for k in ARMS:
        row=metadata["entries"][k]
        file=directory/(k+".bin")
        assert sha(file)==row["field"]and file.stat().st_size==row["size"]
        result[k]=file.read_bytes()
    return result


def sample(model,ctx,depth,pic,fn):
    K,V,_,_,_,_,_,lost=ctx
    out,_=separate(model,V,K[0],480,640,fn)
    out[lost]=0.
    rgb=model[out[...,7].long().clamp_min(0),11:14]
    # The same winning Gaussian supplies both the depth and the colour correction.
    mix=torch.lerp(pic,rgb,out[...,0,None].clamp(0.,1.))
    for name,power in READS.items():
        z,active=rule(out,depth,power)
        yield name,z,torch.where(active[...,None],mix,pic)


@torch.inference_mode()
def grade(s,payloads=None,limit=None):
    from experiments.v3o_controls import metric
    init()
    fn,ray,cnn=kernel(LIB),library(),metric()
    ref=sealed_field(s)
    publish=payloads is None
    if publish:
        assert limit is None
        payloads=fields(s,ref)
    base=layers(ref)
    unique={}
    hashes={}
    for tag,raw in payloads.items():
        digest=sha256(raw).hexdigest()
        hashes[tag]=digest
        if digest not in unique:
            unique[digest]=gpu(decode(raw))
    geo={(k,p):Counter()for k in unique for p in READS}
    col={(k,p):Counter()for k in unique for p in READS}
    it=inputs(s,640)[2]if s in SYNTH else iter(probes(s))
    stream=islice(it,limit)
    views=0
    while batch:=list(islice(stream,4)):
        ctx=geometry(batch)
        _,_,c,d,valid,_,_,_=ctx
        truth=c.float().permute(0,3,1,2).contiguous()
        z,pic=baseline(base,ctx,ray)
        original=z[...,1]
        near0=valid&(original>0.)&(original.double()<d-.1)
        for k,model in unique.items():
            for p,depth,color in sample(model,ctx,original,pic,fn):
                _,q=counts(torch.stack((original,depth),-1),ctx)
                hit=valid&(depth>0.)&(depth.double()<d-.1)
                q.update(new_near=(hit&~near0).sum(),repaired_near=(near0&~hit).sum(),
                         changed=((depth!=original)&valid).sum())
                geo[k,p].update(q)
                rgb=(color*255.).clamp(0.,255.).byte()
                col[k,p].update(image_score(truth,rgb,valid,cnn))
        views+=len(batch)
    scores=[]
    for a,k in hashes.items():
        for p in READS:
            row,=formatted({(a,p):geo[k,p]},{a:col[k,p]},views,dict(scene=s))
            scores.append(row)
    if publish:
        for p in READS:
            r,=[v for v in scores if v["arm"]=="empty" and v["reader"]==p]
            old,=[v for v in read(ROOT/"results/v9_strip_read.csv")
                  if v["scene"]==s and v["reader"]=="band_ray"and v["arm"]=="base"]
            assert all(r[k]==int(old[k])for k in ("sse","ok10","ok2","r3_hit","r7_hit","valid","views"))
        save("v9_partition_read_"+s,scores)
    print("read",s,views,len(scores),len(unique),flush=True)
    return scores


def queue():
    assert (ROOT/"receipts/v9_partition_train.exit").read_text().strip()=="0"
    jobs={s:(set(),"v9_partition_maps",["build",s],[f"v9/committed/{s}/{k}.bin"for k in ARMS]+[
               f"v9/committed/{s}/record.json",f"results/v9_partition_write_{s}.csv"])for s in CASES}
    deps=set(jobs)
    for s in CASES:
        jobs["read_"+s]=(deps,"v9_partition_maps",["read",s],[f"results/v9_partition_read_{s}.csv"])
    run("v9_partition_maps",jobs,4)
    for k in ("write","read"):
        save("v9_partition_"+k,[r for s in CASES for r in read(ROOT/f"results/v9_partition_{k}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,mode,s=sys.argv
        assert s in CASES
        {"build":build,"read":grade}[mode](s)
