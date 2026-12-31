"""Test one-sided changes to actual old Gaussians with a frozen thin foreground."""
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_sources import legacy,read
from experiments.v5_packets import inputs as sensor
from experiments.v8_store import V7,COR,init,gpu
from experiments.v8_grid import get_inputs
from experiments.v8_real_grid import frames
from experiments.v9_strips import (CASES,LAPS,SYNTH,inputs,probes,geometry,library,baseline,
                                    sealed_field,layers,decode,counts)
from experiments.v9_render import image_score,formatted
from experiments.v9_partition_maps import fields as extra
from experiments.v9_peaks import LIB as OVERLAY,kernel,rule,separate
from splatgain.v8_radiance import unpack
from splatgain.v8_support import rewrite
from splatgain.v9_trim import observations,correct,VARIANTS

HOME=ROOT/"v9/trim"
SOURCE=Path(__file__).resolve().parents[1]/"src/splatgain/native/v9_trim.cpp"
LIB=ROOT/"v9/native/trim.so"
PARENTS=("base",*VARIANTS)
LAYERS=("analytic","conditional_11")
EXTRA=("base","paired","weak","strong")


def compile_to(path):
    assert not path.exists()
    path.parent.mkdir(exist_ok=True,parents=True)
    subprocess.run(["g++","-O3","-std=c++17","-fPIC","-shared","-fopenmp","-Wall","-Wextra","-Werror",
                    str(SOURCE),"-o",str(path)],check=True)


def writing(s):
    if s in LAPS:
        n=int(s[-1])
        with legacy():
            from experiments.v3j_protocol import lap,keep
        c,z,k,t,_=sensor(V7/"inputs"/s)
        with np.load(COR/"paths"/str(n)/"track.npz")as ref:
            ids=ref["ids"]
            assert np.array_equal(ids,keep(n))and all(lap(j)!=n for j in ids)
            selected=ids%32==0
            assert np.allclose(t,ref["poses"][selected],atol=1.e-10,rtol=0.)
            group=np.array([lap(j)for j in ids[selected]])
        tag=(group!=group[0]).astype("u1")
    else:
        t,c,z,k=get_inputs(SYNTH[s],640)if s in SYNTH else frames(s,640)[:4]
        tag=np.arange(len(t))%2
    assert z.shape==(len(t),480,640)and set(tag)=={0,1}
    return t,k,z,tag


def self_test(lib):
    n=6
    depth=np.full((n,35,37),5000,dtype="u2")
    depth[:,:,21:]=10000
    t=np.tile(np.eye(4),(n,1,1))
    labels=np.arange(n)%2
    g=np.array([[0,0,1,1,0,0,0,.05,.05,.01,.9,.4,.6,.1]],dtype="f")
    q=observations(lib,g,t,(50.,50.,18.,17.),depth,labels)
    assert q.shape==(1,2,9,3)and np.all(q[:,:,:6,0]==3)and not q[:,:,:6,1:].any()
    assert np.all(q[:,:,6:,1:]==3)and not q[:,:,6:,0].any()
    u,v=correct(torch.from_numpy(g),torch.from_numpy(q),"paired")
    assert u[0,0]<0. and float(v[0,0])>0.
    depth[:]=1000
    assert not observations(lib,g,t,(50.,50.,18.,17.),depth,labels).any()


def bounded(values,original):
    y=values.numpy().copy()
    minimum=original[:,:3].min(0)
    maximum=original[:,:3].max(0)
    # A move out of this layer's quantization bounds is rejected in full.
    outside=((y[:,:3]<minimum)|(y[:,:3]>maximum)).any(1)
    y[outside]=original[outside]
    return y,int(outside.sum())


@torch.inference_mode()
def build(s,lib=LIB,publish=True,examples=VARIANTS):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source=writing(s)
    raw=sealed_field(s)
    before,codes=unpack(raw)
    items=np.vstack(before)
    evidence=observations(lib,items,*source,threads=3)
    hit,free,clear=np.moveaxis(evidence,-1,0)
    folder=HOME/s
    if publish:
        assert lib==LIB and examples==VARIANTS
        folder.mkdir(exist_ok=False,parents=True)
    ledger={}
    results=[]
    for mode in examples:
        after=[]
        logs=[]
        skipped=0
        for g,v in zip(before,np.split(evidence,[len(before[0])]),strict=True):
            y,h=correct(torch.from_numpy(g),torch.from_numpy(v),mode)
            ok,bad=bounded(y,g)
            after.append(ok)
            logs.append(h)
            skipped+=bad
        payload,clipped=rewrite(raw,after)
        assert clipped==0 and len(payload)==len(raw)
        restored,code=unpack(payload)
        now=np.vstack(restored)
        assert all(np.array_equal(v,w)for v,w in zip(codes,code,strict=True))
        assert np.array_equal(now[:,11:],items[:,11:])and np.array_equal(now[:,9],items[:,9])
        assert np.all(now[:,10]<=items[:,10])
        meta=torch.cat(logs)
        movement=np.linalg.norm(items[:,:3]-now[:,:3],axis=1)
        density=now[:,7:9].astype("d").prod(1)/items[:,7:9].astype("d").prod(1)
        assert np.max(density)<1.003
        record=dict(scene=s,arm=mode,frames=len(source[0]),points=len(now),size=len(raw),
            visible=int((hit.sum((1,2))>0).sum()),through=int((free.sum((1,2))>0).sum()),
            grouped=int((clear.sum(2)>0).all(1).sum()),involved=int((meta[:,0]>0.).sum()),
            asymmetric=int(meta[:,3].sum()),outside=skipped,shifted=int((movement>0.).sum()),
            changed=int((items[:,:11]!=now[:,:11]).any(1).sum()),shift_mm=float(1000.*movement.mean()),
            max_mm=float(1000.*movement.max()),area=float(density.mean()),
            relative_weight=float((density*now[:,10]).sum()/items[:,10].astype("d").sum()),
            optical_integral=float((now[:,7:10].astype("d").prod(1)*now[:,10]).sum()/
                                   (items[:,7:10].astype("d").prod(1)*items[:,10]).sum()))
        if publish:
            f=folder/(mode+".bin")
            with f.open("xb")as out:
                out.write(payload)
            assert f.read_bytes()==payload
            ledger[mode]=dict(size=len(payload),field=sha(f))
        results.append(record)
        print(s,mode,record["changed"],record["shifted"],record["optical_integral"],flush=True)
    if publish:
        atomic(folder/"record.json",dict(source=sha256(raw).hexdigest(),entries=ledger))
        save("v9_trim_write_"+s,results)
    return results


def reopen(s,raw):
    folder=HOME/s
    doc=json.loads((folder/"record.json").read_text())
    assert doc["source"]==sha256(raw).hexdigest() and set(doc["entries"])==set(VARIANTS)
    bank={"base":layers(raw)}
    for k in VARIANTS:
        f=folder/(k+".bin")
        assert sha(f)==doc["entries"][k]["field"]and f.stat().st_size==len(raw)
        bank[k]=layers(f.read_bytes())
    return bank


def readings(fields,supplements,ctx,fn,peak):
    K,V,_,_,_,_,_,lost=ctx
    peaks={}
    for a,g in supplements.items():
        out,_=separate(g,V,K[0],480,640,peak)
        out[lost]=0.
        peaks[a]=out
    original=None
    for name,pair in fields.items():
        depths,pic=baseline(pair,ctx,fn)
        z=depths[...,1]
        if original is None:
            assert name=="base"
            original=z,pic
        yield name,"plain",z,pic
        for a,out in peaks.items():
            if a=="analytic"and name not in EXTRA:
                continue
            rgb=supplements[a][out[...,7].long().clamp_min(0),11:14]
            mix=torch.lerp(pic,rgb,out[...,0,None].clamp(0.,1.))
            depth,active=rule(out,z,.70)
            color=torch.where(active[...,None],mix,pic)
            yield name,a,depth,color
            if a=="conditional_11"and name in ("paired","weak","strong"):
                # Explicit extra-map control for lost-ray protection. Account for both maps.
                use=(depth==0.)&(original[0]>0.)
                yield name,"restore",torch.where(use,original[0],depth),torch.where(use[...,None],original[1],color)


@torch.inference_mode()
def grade(s):
    from experiments.v3o_controls import metric
    init()
    fn,peak,cnn=library(),kernel(OVERLAY),metric()
    raw=sealed_field(s)
    fields=reopen(s,raw)
    codes=extra(s,raw)
    thin={a:gpu(decode(codes[a]))for a in LAYERS}
    it=inputs(s,640)[2]if s in SYNTH else iter(probes(s))
    count=0
    geo={}
    colors={}
    while batch:=list(islice(it,4)):
        ctx=geometry(batch)
        _,_,c,d,valid,_,_,_=ctx
        ref=c.float().permute(0,3,1,2).contiguous()
        before=None
        for a,m,z,x in readings(fields,thin,ctx,fn,peak):
            if before is None:
                before=z
            _,q=counts(torch.stack((before,z),-1),ctx)
            old=valid&(before>0.)&(before.double()<d-.10)
            front=valid&(z>0.)&(z.double()<d-.10)
            q.update(new_near=(front&~old).sum(),repaired_near=(old&~front).sum(),
                     changed=(valid&(before!=z)).sum())
            geo.setdefault((a,m),Counter()).update(q)
            pred=(255.*x).clamp(0.,255.).byte()
            colors.setdefault((a,m),Counter()).update(image_score(ref,pred,valid,cnn))
        count+=len(batch)
    result=[]
    for (a,m),q in geo.items():
        extra_bytes=0 if m=="plain"else len(codes["analytic" if m=="analytic"else "conditional_11"])
        size=len(raw)*(1+(m=="restore"))+extra_bytes
        row,=formatted({(a,m):q},{a:colors[a,m]},count,dict(scene=s,size=size))
        if a=="base":
            name="empty"if m=="plain"else m
            old,=[v for v in read(ROOT/"results/v9_partition_read.csv")
                  if v["scene"]==s and v["arm"]==name and v["reader"]=="core"]
            assert all(row[k]==int(old[k])for k in ("views","ok10","ok2","sse","valid_sse","r3_hit","r7_hit"))
        result.append(row)
    assert len(result)==29
    save("v9_trim_read_"+s,result)


def queue():
    assert (ROOT/"receipts/v9_partition_maps.exit").read_text().strip()=="0"
    jobs={"native":(set(),"v9_trim",["native"],["v9/native/trim.so"])}
    for s in CASES:
        jobs[s]=({"native"},"v9_trim",["build",s],[f"v9/trim/{s}/{k}.bin"for k in VARIANTS]+[
                 f"v9/trim/{s}/record.json",f"results/v9_trim_write_{s}.csv"])
    deps=set(jobs)
    for s in CASES:
        jobs["read_"+s]=(deps,"v9_trim",["read",s],[f"results/v9_trim_read_{s}.csv"])
    run("v9_trim",jobs,2)
    for k in ("write","read"):
        save("v9_trim_"+k,[r for s in CASES for r in read(ROOT/f"results/v9_trim_{k}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1:]==["native"]:
        compile_to(LIB)
        self_test(LIB)
    else:
        _,mode,s=sys.argv
        assert s in CASES
        {"build":build,"read":grade}[mode](s)
