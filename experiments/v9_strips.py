"""Acquire compact three-point edits from writes, then measure the committed Gaussian overlays."""
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
import math
import os
import sys
import numpy as np
import torch

from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_controls import save
from experiments.v4_sources import read,TUM
from experiments.v5_score import geometry,ssim,probes
from experiments.v8_store import init,gpu,writes
from experiments.v8_composite import inputs
from experiments.v8_real_grid import frames
from experiments.v8_support_field import buffers
from experiments.v8_ray_compare import library,counts,READS,frozen_output
from experiments.v8_grid import get_inputs
from experiments.v8_radiance import layers,draw
from experiments.v9_witness import CASES,SYNTH,LAPS,WIDTH
from splatgain.v9_strips import nominate,witnesses,ranks,assemble
from splatgain.v5_wire import encode,decode
from splatgain.v8_ray_depth import read as depth_read
from splatgain.v8_profiles import resolve

HOME=ROOT/"v9/strips"
NAMES=("centre","fixed","individual","shared","shared_zero","displaced","half","confirmed")
VIEW=("expected","band_ray")


def writing(s):
    if s in LAPS:
        t,k,z,c,labels=writes(s[-1],"sparse")
        return t,k,z.float()*.001,c,labels
    t,c,z,k=get_inputs(SYNTH[s],640)if s in SYNTH else frames(s,640)[:4]
    return gpu(t),k,gpu(z.astype("f")*.0002),gpu(c,torch.uint8),gpu(np.arange(len(t))%2,torch.long)


def assemble_all(t,k,z,c,labels,budget):
    p=nominate(z,c)
    evidence=witnesses(t,k,z,labels,p)
    h,w=z.shape[1:]
    orders,pose,relaxed,trust,cavity=ranks(p,evidence,t,k,h,w)
    assert torch.isfinite(cavity).all() and torch.isfinite(trust).all()
    assert torch.allclose(cavity.sum(1),torch.ones_like(trust),atol=1.e-5,rtol=0.)
    assert all(len(order)==len(evidence)for order in orders.values())
    zero=torch.zeros_like(pose)
    count=min(len(evidence),budget)
    assert count>0
    for name in NAMES:
        order=orders[name if name in orders else "shared"]
        take=order[:count]
        if name=="half":
            take=take[:max(1,count//2)]
        by_point=name=="individual"
        turn=relaxed if by_point else pose if name in ("shared","half","confirmed")else zero
        gaussian=assemble(p,t,k,take,turn,by_point)
        views=turn[take]if by_point else turn[p["camera"][take]]
        evidence_used=evidence[take,views]
        strong=evidence_used[:,:2].sum(1)>=.5
        if name=="confirmed":
            gaussian[~strong,:,10]=0.
        yield name,gaussian,dict(proposed=len(p["camera"]),budget=budget,selected=len(take),
                     active=int((gaussian[:,1,10]>0.).sum()),multi=int((evidence_used[:,:2].amin(1)>=.25).sum()),
                     complete=int(strong.sum()),turned=int((views!=0).sum()),support=float(trust[take].mean()),
                     clear=float(evidence_used[:,3].mean()),motion_groups=int((pose!=0).sum()))


@torch.inference_mode()
def build(s,publish=True):
    init()
    raw=sealed_field(s)
    pair=layers(raw)
    slots=min(8192,sum(len(g)for g,_ in pair)//30)
    source=writing(s)
    folder=HOME/s
    data={}
    ledger=[]
    records=[]
    if publish:
        folder.mkdir(exist_ok=False,parents=True)
    for name,g,info in assemble_all(*source,slots):
        buf=encode(g.cpu().numpy().reshape(-1,14))
        assert len(buf)==72+60*len(g) and len(decode(buf))==3*len(g)
        if publish:
            path=folder/(name+".bin")
            with path.open("xb")as f:
                f.write(buf)
            assert path.read_bytes()==buf
        data[name]=buf
        ledger.append(dict(arm=name,size=len(buf),field=sha256(buf).hexdigest()))
        records.append(dict(scene=s,arm=name,source_frames=len(source[0]),base_size=len(raw),
                      bytes=len(buf),**info))
    assert tuple(data)==NAMES
    if publish:
        atomic(folder/"overlay.json",dict(base=sha256(raw).hexdigest(),fields=ledger))
        save("v9_strip_write_"+s,records)
    print(s,len(data),slots,records[3]["proposed"],records[3]["complete"],flush=True)
    return data


def sealed_field(s):
    return buffers(s,WIDTH.get(s,640))["mass"]


def overlays(s,raw):
    folder=HOME/s
    record=json.loads((folder/"overlay.json").read_text())
    assert record["base"]==sha256(raw).hexdigest()and [q["arm"]for q in record["fields"]]==list(NAMES)
    selected={}
    for v in record["fields"]:
        name=v["arm"]
        path=folder/(name+".bin")
        assert sha(path)==v["field"] and path.stat().st_size==v["size"]
        selected[name]=path.read_bytes()
    return selected


def baseline(pair,ctx,fn):
    k,v,c,_,_,_,_,lost=ctx
    z,_,_=frozen_output(tuple(g for g,_ in pair),ctx,fn)
    expected,x=draw(pair,v,k[0],480,640,lost)
    assert torch.equal(z[...,0].double(),expected)
    return z[...,[READS.index(m)for m in VIEW]],x


def expose(g,ctx,fn):
    k,v,c,_,_,_,_,lost=ctx
    def one(a):
        values,color,alpha,_=depth_read(a,v,k[0],480,640,fn)
        values[lost]=0.
        color[lost]=0.
        alpha[lost]=0.
        return values[...,[READS.index(m)for m in VIEW]],color,alpha
    return one(g[:,1].contiguous()),one(g[:,[0,2]].reshape(-1,14))


def apply_overlay(base,front,rear,rule="near"):
    z,c=base
    result=[]
    for idx in range(len(VIEW)):
        def single(h):
            return h[0][...,idx],h[1],h[2]
        depth,col=resolve((z[...,idx],c,None),single(front),single(rear),rule)
        result.append((depth,col))
    return result


def evaluate(source,ctx,fn):
    pair,fields=source
    base=baseline(pair,ctx,fn)
    for k,m in enumerate(VIEW):
        yield "base",m,base[0][...,k],base[1]
    for a,g in fields.items():
        front,rear=expose(g,ctx,fn)
        for mode in (("near","front","strict") if a=="shared"else ("near",)):
            name=a if mode=="near"else "shared_"+mode
            for reader,(z,x)in zip(VIEW,apply_overlay(base,front,rear,mode),strict=True):
                yield name,reader,z,x


@torch.inference_mode()
def grade(s,payloads=None,limit=None):
    from experiments.v3o_controls import metric
    init()
    fn=library()
    cnn=metric()
    publish=payloads is None
    raw=sealed_field(s)
    if publish:
        assert limit is None
        payloads=overlays(s,raw)
    pair=layers(raw)
    fields={k:gpu(decode(v)).view(-1,3,14)for k,v in payloads.items()}
    totals={}
    iterator=inputs(s,640)[2]if s in SYNTH else iter(probes(s))
    stream=islice(iterator,limit)
    views=0
    while batch:=list(islice(stream,3 if s in LAPS else 4)):
        ctx=geometry(batch)
        K,V,c,d,valid,edge,_,lost=ctx
        ref=c.float().permute(0,3,1,2).contiguous()
        base={}
        for a,m,z,x in evaluate((pair,fields),ctx,fn):
            if a=="base":
                base[m]=z
            hit=base[m]
            _,q=counts(torch.stack((hit,z),-1),ctx)
            changed=(hit!=z)&valid
            well=(z>0.)&((z.double()-d).abs()<=.1)&valid
            pred=(x*255.).clamp(0.,255.).byte().float().permute(0,3,1,2).contiguous()
            q.update(changed=changed.sum(),kept=(well&changed).sum(),
                     new_near=(valid&(z>0.)&(z.double()<d-.10)&~((hit>0.)&(hit.double()<d-.10))).sum(),
                     sse=(ref-pred).square().sum(dtype=torch.double))
            if m=="expected":
                q.update(ssim=ssim(ref/255.,pred/255.).sum(),lpips=cnn(ref/127.5-1.,pred/127.5-1.).double().sum())
            totals.setdefault((a,m),Counter()).update(q)
        views+=len(batch)
    rows=[]
    for (a,m),r in totals.items():
        v=dict(scene=s,arm=a,reader=m,views=views,**{k:int(t)for k,t in r.items()if k not in ("ssim","lpips")},
               psnr=10*math.log10(3*480*640*views*255**2/int(r["sse"])),
               ssim=float(r["ssim"])/views if m=="expected"else "",
               lpips=float(r["lpips"])/views if m=="expected"else "")
        if a=="base" and limit is None:
            signed,=[t for t in read(ROOT/"results/support_field_read.csv")
                     if t["scene"]==s and int(t["width"])==WIDTH.get(s,640) and t["arm"]=="mass"and t["reader"]==m]
            assert all(int(signed[t])==v[t]for t in ("valid","views","ok10","ok2","r3_hit","r7_hit","sse"))
        rows.append(v)
    if publish:
        save("v9_strip_read_"+s,rows)
    print("read",s,views,len(rows),flush=True)
    return rows


def queue():
    assert (ROOT/"receipts/v9_observed.exit").read_text().strip()=="0"
    jobs={s:(set(),"v9_strips",["build",s],[f"v9/strips/{s}/{k}.bin"for k in NAMES]+[
          f"v9/strips/{s}/overlay.json",f"results/v9_strip_write_{s}.csv"])for s in CASES}
    earlier=set(jobs)
    for s in CASES:
        jobs["read_"+s]=(earlier,"v9_strips",["grade",s],[f"results/v9_strip_read_{s}.csv"])
    run("v9_strips",jobs,4)
    for tag in ("write","read"):
        save("v9_strip_"+tag,[v for s in CASES for v in read(ROOT/f"results/v9_strip_{tag}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,cmd,s=sys.argv
        assert s in CASES
        {"build":build,"grade":grade}[cmd](s)
