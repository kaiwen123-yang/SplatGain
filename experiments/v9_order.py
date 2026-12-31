"""Range-order diagnostics and signed physical corrections. Never open the registered office."""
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
from experiments.v4_sources import read
from experiments.v9_strips import (CASES,SYNTH,LAPS,inputs,geometry,probes,library,init,writing,
                                   frozen_output,layers,draw,counts,sealed_field,READS)
from experiments.v9_render import formatted,image_score
from experiments.v9_trim import bounded
from splatgain.v8_radiance import unpack
from splatgain.v8_support import rewrite
from splatgain.v9_order import adjust,estimates,accumulate,field,native,reference

HOME=ROOT/"v9/order"
SRC=Path(__file__).resolve().parents[1]/"src/splatgain/native/v9_order.cu"
LIB=ROOT/"v9/native/order.so"
METHODS=("order","reverse","direct","measured","both","misplaced")
LOOK=("front","symmetric","back","shift","intersection")


def compile_to(dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    assert not dst.exists()
    subprocess.run(["nvcc","-O3","-arch=sm_120","-std=c++17","--shared","-Xcompiler","-fPIC",
                    str(SRC),"-o",str(dst)],check=True)


def test(lib):
    init()
    K=torch.tensor([[72.,0.,20.5],[0.,72.,22.5],[0.,0.,1.]],device="cuda")
    q=torch.tensor([[0.,0.,1.,1.,0.,0.,0.,.01,.01,.003,.9,.1,.6,.7]],device="cuda")
    V=torch.eye(4,device="cuda")[None].repeat(2,1,1)
    g=q.repeat(2,1)
    g[:,2]=q.new_tensor([.97,1.03])
    z,info=field((g,),V,K,35,41,library(),native(lib))
    expected=reference(g[:,10],g[:,2])
    torch.testing.assert_close(z[0,22,20]+info[0,22,20,:3],expected,atol=2.e-6,rtol=0.)
    assert int(info[0,22,20,6])==2 and torch.equal(info[0],info[1])
    assert not info[:,0,0].any()
    print("two ordered splats",expected.tolist(),flush=True)


@torch.inference_mode()
def build(s,lib=LIB,publish=True,limit=None):
    assert s in CASES and (not publish or (limit is None and lib==LIB))
    init()
    t,k,z,c,labels=writing(s)
    if limit:
        t,z,labels=t[:limit],z[:limit],labels[:limit]
    raw=sealed_field(s)
    pair=layers(raw)
    g=torch.cat([v for v,_ in pair])
    K=t.new_tensor([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    V=torch.linalg.inv(t)
    moments=g.new_zeros(len(g),2,5)
    ray,fn=library(),native(lib)
    for start in range(0,len(t),4):
        group=slice(start,start+4)
        original,stats=field(tuple(v for v,_ in pair),V[group],K,*z.shape[1:],ray,fn)
        moments+=accumulate(g,V[group],K,z[group],labels[group],original,stats)
    assert torch.isfinite(moments).all()
    targets=estimates(moments)
    assert tuple(targets)==METHODS
    source,codes=unpack(raw)
    directory=HOME/s
    records={}
    if publish:
        directory.mkdir(exist_ok=False,parents=True)
    rows=[]
    for name,delta in targets.items():
        moved=adjust(g,delta)
        changes=[]
        skipped=0
        for q,old in zip(moved.cpu().split([len(x)for x in source]),source,strict=True):
            result,excess=bounded(q,old)
            changes.append(result)
            skipped+=excess
        payload,clipped=rewrite(raw,changes)
        assert not clipped and len(payload)==len(raw)
        values,slopes=unpack(payload)
        assert all(np.array_equal(x[:,3:],y[:,3:])for x,y in zip(values,source,strict=True))
        assert all(np.array_equal(x,y)for x,y in zip(slopes,codes,strict=True))
        amount=np.linalg.norm(np.vstack(values)[:,:3]-np.vstack(source)[:,:3],axis=1)
        if publish:
            f=directory/(name+".bin")
            with f.open("xb")as stream:
                stream.write(payload)
            assert f.read_bytes()==payload
            records[name]=sha(f)
        rows.append(dict(scene=s,arm=name,writes=len(t),points=len(g),size=len(raw),
                 coverage=int((moments[:,:,0].sum(1)>0.).sum()),both=int((moments[:,:,0]>0.).all(1).sum()),
                 proposed=int((delta!=0).sum()),skipped=skipped,moved=int((amount>0.).sum()),
                 mean_mm=float(1000*amount.mean()),max_mm=float(1000*amount.max())))
    if publish:
        atomic(directory/"record.json",dict(original=sha256(raw).hexdigest(),entries=records))
        save("v9_order_write_"+s,rows)
    print(s,len(t),len(g),rows[0]["mean_mm"],rows[4]["mean_mm"],flush=True)
    return rows


def reopen(s,raw):
    folder=HOME/s
    info=json.loads((folder/"record.json").read_text())
    assert info["original"]==sha256(raw).hexdigest()and set(info["entries"])==set(METHODS)
    for a in METHODS:
        f=folder/(a+".bin")
        assert sha(f)==info["entries"][a]and f.stat().st_size==len(raw)
        yield a,layers(f.read_bytes())


def alternative(z,q):
    front,flat,back,left,right,var,n,opacity=q.unbind(-1)
    shift=flat-front
    # All shifts are clipped relative to the already selected band. No new visibility.
    for k,d in zip(LOOK,(front,flat,back,shift,right-left),strict=True):
        yield k,torch.where(z>0.,z+d.clamp(-.05,.05),z)


@torch.inference_mode()
def grade(s):
    from experiments.v3o_controls import metric
    init()
    ray,fn,cnn=library(),native(LIB),metric()
    raw=sealed_field(s)
    inputs0={"base":layers(raw),**dict(reopen(s,raw))}
    it=inputs(s,640)[2]if s in SYNTH else iter(probes(s))
    geo={}
    cols={}
    count=0
    while batch:=list(islice(it,4)):
        ctx=geometry(batch)
        K,V,c,d,valid,_,_,lost=ctx
        truth=c.float().permute(0,3,1,2).contiguous()
        for k,pair in inputs0.items():
            cloud=tuple(v for v,_ in pair)
            if k=="base":
                z,terms=field(cloud,V,K[0],480,640,ray,fn)
                z[lost]=0.
                terms[lost]=0.
                ref=z
                names=[("base",z),*alternative(z,terms)]
            else:
                all_depth,_,_=frozen_output(cloud,ctx,ray)
                names=[(k,all_depth[...,READS.index("band_ray")])]
            _,rgb=draw(pair,V,K[0],480,640,lost)
            colors=image_score(truth,(255.*rgb).clamp(0.,255.).byte(),valid,cnn)
            for name,v in names:
                _,row=counts(torch.stack((ref,v),-1),ctx)
                # One subtraction only for totals, transitions and the narrow interval.
                delta=v.double()-d
                old=ref.double()-d
                hit=(v>0.)&valid
                near=hit&(delta<-.10)
                before=valid&(ref>0.)&(old<-.10)
                win=hit&(delta.abs()<=.02)
                was=valid&(ref>0.)&(old.abs()<=.02)
                row.update(near2=(hit&(delta<-.02)).sum(),far2=(hit&(delta>.02)).sum(),
                           fixed2=(win&~was).sum(),broken2=(was&~win).sum(),
                           new_near=(near&~before).sum(),repaired_near=(before&~near).sum(),
                           changed=(valid&(v!=ref)).sum())
                geo.setdefault((name,"band_ray"),Counter()).update(row)
                cols.setdefault(name,Counter()).update(colors)
        count+=len(batch)
    out=formatted(geo,cols,count,dict(scene=s))
    source,=[v for v in read(ROOT/"results/v9_partition_read.csv")if v["scene"]==s and
             v["arm"]=="empty"and v["reader"]=="core"]
    assert all(int(source[k])==out[0][k]for k in ("ok2","ok10","sse","r3_hit","r7_hit","valid","views"))
    assert len(out)==12
    save("v9_order_read_"+s,out)


def queue():
    assert (ROOT/"receipts/v9_motion.exit").read_text().strip()=="0"
    jobs={"native":(set(),"v9_order",["native"],["v9/native/order.so"])}
    for s in CASES:
        jobs[s]=({"native"},"v9_order",["build",s],[f"v9/order/{s}/{a}.bin"for a in METHODS]+[
                     f"v9/order/{s}/record.json",f"results/v9_order_write_{s}.csv"])
    deps=set(jobs)
    for s in CASES:
        jobs["read_"+s]=(deps,"v9_order",["read",s],[f"results/v9_order_read_{s}.csv"])
    run("v9_order",jobs,3)
    for k in ("read","write"):
        save("v9_order_"+k,[v for s in CASES for v in read(ROOT/f"results/v9_order_{k}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1:]==["native"]:
        compile_to(LIB)
        test(LIB)
    else:
        _,mode,s=sys.argv
        assert s in CASES
        {"build":build,"read":grade}[mode](s)
