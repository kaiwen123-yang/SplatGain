"""Attach a radiance correction to directions with colour but no measured range."""
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
import math
import os
import sys
import time

import numpy as np
import torch
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_sources import read,TUM
from experiments.v4_controls import save
from experiments.v5_score import geometry,ssim
from experiments.v8_composite import CASES,ICL,inputs
from experiments.v8_store import init,gpu
from experiments.v8_grid import files,get_inputs
from experiments.v8_condition_data import source
from experiments.v8_radiance import layers,projected
from experiments.v8_grade import join
from experiments.v8_panel import dot
from splatgain.v7_stream import checked_stream
from splatgain.v8_deploy import K,observations
from splatgain import v8_unranged as op

HOME=ROOT/"unranged"
RULES=("mix",*op.MODES,"opposite")


def field(s,w,identity_only=False):
    """Only a delivered map, registered cameras and actual writing RGB-D."""
    assert (s,w)in CASES
    if (s,w)in ICL:
        args=ICL[s,w]
        _,_,data=files(args,w,4)
        if not identity_only:
            t,c,z,k=get_inputs(args,w)
    elif s in TUM:
        rec,=[v for v in read(ROOT/"results/color_clock.csv")
              if v["scene"]==s and v["rep"]=="1"and v["arm"]=="vector"]
        parent=ROOT/"color_clock/1/vector"/f"{int(rec['position']):04d}"
        assert sha(parent/"field.bin")==rec["map_id"]
        if not identity_only:
            src=parent/"tracker/mav0"
            status=json.loads((parent/"result.json").read_text())
            assert status["sensor"]==checked_stream(src/"coarse.bin",int(rec["writes"]))
            assert sha(src/"gt_trajectory.csv")==rec["camera"]
            t,c,z=observations(src)
            k=K
        data=(parent/"field.bin").read_bytes()
    else:
        if not identity_only:
            _,c,z,k,t,_,_=source(s)
        path=ROOT/"radiance"/s
        rec,=[v for v in json.loads((path/"sealed.json").read_text()) if v["arm"]=="unit_3"]
        assert sha(path/"unit_3.bin")==rec["field"]
        data=(path/"unit_3.bin").read_bytes()
    if identity_only:
        return sha256(data).hexdigest()
    assert len(c)==len(z)==len(t) and c.shape==(*z.shape,3) and z.shape[2]==w
    return (t,c,z,k),layers(data),sha256(data).hexdigest()


@torch.inference_mode()
def estimate(pair,t,c,z,k):
    n,h,w=z.shape
    assert tuple(c.shape)==(n,h,w,3)
    stats=torch.zeros((4,op.CELLS,4),device="cuda",dtype=torch.double)
    k=gpu([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    poses=gpu(t)
    torch.cuda.synchronize()
    tick=time.perf_counter()
    for j in range(0,n,4):
        take=poses[j:j+4]
        ids=op.angular(k,take[:,:3,:3],h,w)
        lost=torch.zeros(len(take),dtype=torch.bool,device="cuda")
        old,new=projected(pair,torch.linalg.inv(take),k,h,w,lost,centre=take[:,:3,3])
        _,x=join(old,new,"mix_rgb")
        op.accumulate(stats,ids,gpu(c[j:j+4],torch.uint8),x,gpu(z[j:j+4].astype("i"),torch.int32),
                      op.mass(old,new),j)
    learned=op.fitted(stats)
    assert tuple(learned)==op.MODES
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-tick
    return learned,stats,elapsed


@torch.inference_mode()
def learn(s,w,publish=True,prefix=None):
    init()
    (t,c,z,k),pair,identity=field(s,w)
    if prefix:
        assert not publish
        t,c,z=t[:prefix],c[:prefix],z[:prefix]
    n,h,w=z.shape
    learned,stats,elapsed=estimate(pair,t,c,z,k)
    unseen=stats[1]+stats[2]
    rows=[]
    path=HOME/f"{s}_{w}"
    if publish:
        path.mkdir(exist_ok=False,parents=True)
    blobs={}
    record={}
    for arm,table in learned.items():
        raw=op.encode(table)
        assert len(raw)==op.SIZE
        if publish:
            out=path/(arm+".bin")
            with out.open("xb")as f:
                f.write(raw)
            assert out.read_bytes()==raw
            record[arm]=dict(size=len(raw),sha=sha(out))
        code=op.unpack(raw,stats.device)
        assert torch.equal(code,table)
        blobs[arm]=code
        loss=op.cost(unseen,code,True)
        if arm in ("fit","cross"):
            assert (loss<1.e-8).all()
        rows.append(dict(scene=s,width=w,arm=arm,writes=n,pixels=n*h*w,unknown=int(stats[0,:,0].sum()),
                         cells=int((stats[0,:,0]>0).sum()),changed=int((code!=13).any(-1).sum()),
                         size=len(raw),linear_delta=float(op.cost(unseen,code).sum()),
                         penalised_delta=float(loss.sum()),known_delta=float(op.cost(stats[3],code).sum()),
                         elapsed=elapsed))
    if publish:
        atomic(path/"record.json",dict(field=identity,records=record))
        save(f"unranged_{s}_{w}",rows)
    print("write",s,w,n,rows[2]["unknown"],rows[2]["changed"],elapsed,flush=True)
    return blobs,rows


def reopen(s,w,field_hash):
    path=HOME/f"{s}_{w}"
    stamp=json.loads((path/"record.json").read_text())
    assert stamp["field"]==field_hash and set(stamp["records"])==set(op.MODES)
    out={}
    for name,item in stamp["records"].items():
        f=path/(name+".bin")
        assert item["size"]==f.stat().st_size==op.SIZE and item["sha"]==sha(f)
        out[name]=op.unpack(f.read_bytes(),"cuda")
    return out


def external(s,w):
    if s in TUM:
        from experiments.v8_color_surface import field as original
        return original(s,"go","1")
    if (s,w)in ICL:
        from experiments.v8_icl_strong import larger,baseline
        from experiments.v3h_render import scene
        _,p=baseline.receipt(s) if w==160 else larger(w,ICL[s,w])
        row,=[r for r in read(ROOT/"results/icl_readers.csv")
              if r["scene"]==s and r["model"]=="go"+str(w)and r["reader"]=="expected"]
        return scene(p),row
    return None,None


@torch.inference_mode()
def grade(s,w,blobs=None,limit=None):
    from experiments.v3o_controls import metric
    init()
    cnn=metric()
    publish=blobs is None
    if publish:
        assert limit is None
        blobs=reopen(s,w,field(s,w,identity_only=True))
    maps={k:op.decode_bytes(b).float()for k,b in blobs.items()}
    pair,q,samples,b=inputs(s,w)
    ext,ref=external(s,w)
    modes=RULES+(()if ext is None else ("go",))
    totals={a:Counter()for a in modes}
    views=0
    samples=islice(samples,limit)
    while batch:=list(islice(samples,b)):
        ctx=geometry(batch)
        k,v,c,d,valid,edge,_,lost=ctx
        h,width=d.shape[1:]
        old,new=projected(pair,v,k[0],h,width,lost)
        z,x=join(old,new,"mix_rgb")
        t=op.mass(old,new)
        t[lost]=0.
        T=torch.linalg.inv(v)[:,:3,:3]
        ids=op.angular(k[0],T,h,width)
        other=op.angular(k[0],-T,h,width)
        predictions={"mix":x}
        for a in op.MODES:
            predictions[a]=op.apply(x,t,ids,maps[a])
        predictions["opposite"]=op.apply(x,t,other,maps["fit"])
        target=c.float().permute(0,3,1,2).contiguous()
        empty=(z==0.)&~lost[:,None,None]
        for a in modes:
            if a=="go":
                depth,pic=dot(ext,ctx,"standard")
            else:
                depth=z
                pic=(255.*predictions[a]).clamp(0.,255.).byte()
            pred=pic.float().permute(0,3,1,2).contiguous()
            err=(pred-target).square().sum(1)
            yes=depth>0.
            totals[a].update(dict(sse=err.sum(dtype=torch.double),
                valid_sse=(err*valid).sum(dtype=torch.double),empty_sse=(err*empty).sum(dtype=torch.double),
                edge_sse=(err*edge).sum(dtype=torch.double),empty=empty.sum(),empty_valid=(empty&valid).sum(),
                valid=valid.sum(),hit=yes.sum(),ok10=(yes&valid&((d-depth).abs()<=.10)).sum(),
                ok2=(yes&valid&((d-depth).abs()<=.02)).sum(),unmeasured_hit=(~valid&yes).sum(),
                ssim=ssim(pred/255.,target/255.).sum(),lpips=cnn(target/127.5-1.,pred/127.5-1.).double().sum()))
        views+=len(batch)
    rows=[]
    for arm,vals in totals.items():
        u={k:int(v)for k,v in vals.items()if k not in ("ssim","lpips")}
        pixels=views*480*640
        def psnr(q,n):
            return 10.*math.log10(3*n*255**2/q) if q and n else 0.
        row=dict(scene=s,width=w,arm=arm,views=views,pixels=pixels,**u,
            psnr=psnr(u["sse"],pixels),known_psnr=psnr(u["valid_sse"],u["valid"]),
            unknown_psnr=psnr(u["sse"]-u["valid_sse"],pixels-u["valid"]),
            ssim=float(vals["ssim"])/views,lpips=float(vals["lpips"])/views)
        rows.append(row)
        if limit is None and arm in ("mix","go"):
            expected=q if arm=="mix" else ref
            for k in ("sse","views","valid","ok10"):
                assert row[k]==int(expected[k]),(s,w,k,arm,row[k],expected[k])
    if publish:
        save(f"unranged_read_{s}_{w}",rows)
    print("views",s,w,views,flush=True)
    return rows


def queue():
    assert (ROOT/"receipts/composite.exit").read_text().strip()=="0"
    jobs={}
    for s,w in CASES:
        label=f"{s}_{w}"
        items=[f"unranged/{label}/{x}.bin"for x in op.MODES]+[f"unranged/{label}/record.json"]
        jobs["learn_"+label]=(set(),"v8_unranged",["learn",s,str(w)],items+[f"results/unranged_{label}.csv"])
    deps=set(jobs)
    for s,w in CASES:
        label=f"{s}_{w}"
        jobs["grade_"+label]=(deps,"v8_unranged",["grade",s,str(w)],[f"results/unranged_read_{label}.csv"])
    run("unranged",jobs,4)
    for a in ("unranged","unranged_read"):
        save(a,[t for s,w in CASES for t in read(ROOT/f"results/{a}_{s}_{w}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,cmd,s,w=sys.argv
        assert (s,int(w))in CASES
        {"learn":learn,"grade":grade}[cmd](s,int(w))
