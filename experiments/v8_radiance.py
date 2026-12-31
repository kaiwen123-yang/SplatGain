"""Appearance only on the 22 public development recordings and three fixed revisit folds."""
from collections import Counter
from contextlib import contextmanager
import fcntl
from itertools import islice
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_sources import read,TUM
from experiments.v4_controls import save
from experiments.v5_score import probes,geometry,ssim
from experiments.v8_native import NATIVE
from experiments.v8_store import V7,gpu,init,parts
from experiments.v8_condition_data import SCENES,source
from experiments.v8_extra import SITES,recorded
from experiments.v8_ray_compare import sealed
from experiments.v8_residual_map import HOME
from experiments.v8_grade import join
from splatgain.v8_radiance import collect,appearance,fit,encode,unpack,certify
from splatgain.v8_deploy import observations
from splatgain.v7_stream import checked_stream
from splatgain.v8_adjoint import transport

CODE=Path(__file__).resolve().parents[1]
SOURCE=CODE/"src/splatgain/native/v8_adjoint.cu"
DEST=ROOT/"radiance"
CONFIGS=tuple((k+"_"+str(d),k=="anchor",d)for k in ("unit","anchor")for d in (0,1,3))
ARMS=tuple(k for k,_,_ in CONFIGS)


def library():
    p=ROOT/"tmp"/("views-"+sha(SOURCE)[:24]+"-120.so")
    with p.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not p.exists():
            tmp=p.with_suffix(".part")
            subprocess.run(["nvcc","-DSG_PER_CAMERA","-arch=sm_120","-std=c++17","-O3","-Xcompiler",
                            "-fPIC","-shared",str(SOURCE),"-o",str(tmp)],check=True)
            tmp.replace(p)
    return p


def origin(s):
    if s in TUM:
        item,=[r for r in read(ROOT/"results/validation.csv")
               if r["rep"]=="1" and r["arm"]=="odds" and r["scene"]==s]
        folder=ROOT/"validation/1/odds"/f"{int(item['position']):04d}"
        src=folder/"tracker/mav0"
        raw=(folder/"field.bin").read_bytes()
        assert sha(folder/"field.bin")==item["map_id"] and sha(src/"gt_trajectory.csv")==item["camera"]
        rec=json.loads((folder/"result.json").read_text())
        assert rec["field"]==item["map_id"] and rec["camera"]==item["camera"]
        assert checked_stream(src/"coarse.bin",int(item["writes"]))==rec["sensor"]
        ref,=[r for r in read(ROOT/"results/validation_score.csv")if r["scene"]==s and r["arm"]=="odds_1"]
    else:
        raw=sealed(HOME/s,"odds_11")
        ref,=[r for r in read(ROOT/"results/residual_score.csv")if r["scene"]==s and r["arm"]=="odds_11"]
    return raw,ref


def layers(raw):
    fields,slopes=unpack(raw)
    return tuple((gpu(g),gpu(v.copy(),torch.int8))for g,v in zip(fields,slopes,strict=True))


def plain(raw):
    return tuple((gpu(g),torch.empty((len(g),3,0),dtype=torch.int8,device="cuda"))for g in parts(raw))


def projected(pair,V,K,h,w,lost,mode="live",centre=None):
    import gsplat
    if centre is None:
        centre=torch.linalg.inv(V)[:,:3,3]
    def project(g,q):
        params=[g[:,v].contiguous()for v in (slice(0,3),slice(3,7),slice(7,10),10)]
        rgb=appearance(g,q,centre,mode)
        image,alpha,_=gsplat.rasterization(*params,rgb,V.contiguous(),K[None].repeat(len(V),1,1),w,h,
                     packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED",
                     backgrounds=V.new_full((len(V),3),.05))
        image[lost]=0.
        alpha[lost]=0.
        a=alpha[...,0]
        return torch.where(a>=.5,image[...,3],0.).double(),image[...,:3],a
    return tuple(project(g,q)for g,q in pair)


def draw(pair,V,K,h,w,lost,mode="live",centre=None):
    return join(*projected(pair,V,K,h,w,lost,mode,centre),"mix_rgb")


def source_cost(pair,stream):
    t,k,z,c=stream
    K=gpu([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    values=torch.zeros(2,device=t.device,dtype=torch.double)
    for start in range(0,len(t),4):
        ix=slice(start,start+4)
        poles=t[ix]
        depth,rgb=draw(pair,torch.linalg.inv(poles),K,*z.shape[1:],
                       torch.zeros(len(poles),device=t.device,dtype=torch.bool),centre=poles[:,:3,3])
        err=(rgb-c[ix]/255.).double().square().sum(-1)
        meas=z[ix].double()*.001
        weight=torch.where(meas>=.30,.12+.88/(1.+((depth-meas)/.08).square()),.24)
        values+=torch.stack([err.sum(),(weight*err).sum()])
    return values.tolist()


@torch.no_grad()
def build(s,publish=True):
    assert s in SCENES
    init()
    lib=library()
    raw,_=origin(s)
    _,c,z,k,t,_,_=source(s)
    if s in TUM:
        item,=[r for r in read(ROOT/"results/validation.csv")
               if r["rep"]=="1" and r["arm"]=="odds" and r["scene"]==s]
        folder=ROOT/"validation/1/odds"/f"{int(item['position']):04d}"
        t2,c2,z2=observations(folder/"tracker/mav0")
        assert np.array_equal(c,c2)and np.array_equal(z,z2)and np.allclose(t,t2,atol=1.e-7,rtol=0.)
        t,c,z=t2,c2,z2
    stream=(gpu(t),k,gpu(z.astype("f")*.2),gpu(c,torch.uint8))
    base=plain(raw)
    pair=tuple(g for g,q in base)
    old=torch.cat([g[:,11:14]for g in pair])
    before=source_cost(base,stream)
    dest=DEST/s
    if publish:
        dest.mkdir(exist_ok=False,parents=True)
    rows=[]
    ledger=[]
    for arm,anchor,channels in CONFIGS:
        if channels==0:
            torch.cuda.synchronize()
            tick=perf_counter()
            stats=collect(pair,*stream,lib,batch=4,anchored=anchor)
            torch.cuda.synchronize()
            spent=perf_counter()-tick
            original=torch.cat(transport(pair,*stream,NATIVE/"adjoint.so",batch=2,anchored=anchor))
            # The previously deployed implementation damps its depth-weighted pass more.
            original_ridge=1.08 if anchor else 1.005
            uncapped=(old+.95*stats[:,0,4:]/(original_ridge*stats[:,0,:1]+.025)).clamp(0.,1.)
            mismatch=float((uncapped-original).abs().max())
            assert mismatch<.0005
        t0=perf_counter()
        byte,code,gain=fit(stats,old,channels)
        assert (gain<=0.).all()
        payload=encode(raw,byte.cpu().numpy(),code.cpu().numpy())
        if publish:
            path=dest/(arm+".bin")
            with path.open("xb")as f:
                f.write(payload)
            assert path.read_bytes()==payload
            ledger.append(dict(arm=arm,size=len(payload),field=sha(path)))
        reconstructed=layers(payload)
        for (x,q),(a,_) in zip(reconstructed,base,strict=True):
            assert torch.equal(x[:,:11],a[:,:11])
            if channels:
                assert (q.float().norm(dim=1)/512.<=torch.minimum(x[:,11:],1.-x[:,11:])+1.e-6).all()
        torch.cuda.synchronize()
        build_s=perf_counter()-t0
        after=source_cost(reconstructed,stream)
        bound=float(gain.double().sum())
        change=after[int(anchor)]-before[int(anchor)]
        row=dict(scene=s,arm=arm,views=len(t),points=len(old),original_bytes=len(raw),size=len(payload),
                 slopes=int((code!=0).flatten(1).any(1).sum()),base_sse=before[0],after_sse=after[0],
                 base_weighted=before[1],after_weighted=after[1],bound=bound,delta=change,excess=change-bound,
                 collect_s=spent,fit_encode_check_s=build_s,max_color_difference=mismatch)
        print(row,flush=True)
        rows.append(row)
    if publish:
        atomic(dest/"sealed.json",ledger)
        save("radiance_"+s,rows)
    return rows


def read_files(s):
    root=DEST/s
    table=json.loads((root/"sealed.json").read_text())
    assert tuple(r["arm"] for r in table)==ARMS
    original,_=origin(s)
    base=plain(original)
    yield "original",base,"live"
    for record in table:
        p=root/(record["arm"]+".bin")
        assert sha(p)==record["field"] and p.stat().st_size==record["size"]
        pair=layers(p.read_bytes())
        for (x,_),(g,_)in zip(pair,base,strict=True):
            assert torch.equal(x[:,:11],g[:,:11])
        yield record["arm"],pair,"live"
        if pair[0][1].shape[-1]:
            for k in ("flat","reverse"):
                yield record["arm"]+"_"+k,pair,k


@contextmanager
def query(s):
    if s not in SITES:
        yield iter(probes(s))
    else:
        from experiments import v7_unseal
        folder=DEST/s/"audit"
        (folder/"results").mkdir(parents=True,exist_ok=False)
        with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=folder):
            yield iter(v7_unseal.probes(s))
        prior,=[q for q in read(V7/"results/fresh_queries.csv")if q["scene"]==s]
        assert json.loads((folder/"results"/(s+".json")).read_text())["hash"]==prior["hash"]


@torch.inference_mode()
def grade(s):
    from experiments.v3o_controls import metric
    init()
    _,ref=origin(s)
    cnn=metric()
    versions=list(read_files(s))
    data={k:Counter() for k,_,_ in versions}
    assert len(data)==15
    views=channels=0
    with query(s)as samples:
        while True:
            batch=list(islice(samples,3))
            if not batch:
                break
            K,V,c,d,valid,_,_,missing=geometry(batch)
            image=c.float().permute(0,3,1,2).contiguous()
            first=None
            for k,pair,mode in versions:
                depth,x=draw(pair,V,K[0],*d.shape[1:],missing,mode)
                if first is None:
                    first=depth
                elif not torch.equal(first,depth):
                    raise ValueError("colour changed the returned geometry")
                pred=(255.*x).clamp(0,255).byte().float().permute(0,3,1,2).contiguous()
                sse=(pred-image).square().sum(dtype=torch.double)
                data[k].update(dict(sse=sse,ssim=ssim(image/255.,pred/255.).sum(),
                     lpips=cnn(image/127.5-1.,pred/127.5-1.).double().sum(),
                     ok10=(valid&(depth>0.)&((depth-d).abs()<=.10)).sum(),valid=valid.sum()))
            views+=len(V)
            channels+=c.numel()
    rows=[dict(scene=s,arm=k,views=views,channels=channels,valid=int(v["valid"]),ok10=int(v["ok10"]),
               sse=int(v["sse"]),psnr=10.*math.log10(channels*255**2/int(v["sse"])),
               ssim=float(v["ssim"])/views,lpips=float(v["lpips"])/views) for k,v in data.items()]
    for k in ("views","channels","valid","ok10","sse"):
        assert rows[0][k]==int(ref[k]),(s,k,rows[0][k],ref[k])
    save("radiance_score_"+s,rows)


def queue():
    jobs={}
    for s in SCENES:
        files=[f"radiance/{s}/{n}" for n in ("sealed.json",*(k+".bin"for k in ARMS))]
        jobs["write_"+s]=(set(),"v8_radiance",["build",s],files+[f"results/radiance_{s}.csv"])
    deps=set(jobs)
    for s in SCENES:
        jobs["read_"+s]=(deps,"v8_radiance",["read",s],[f"results/radiance_score_{s}.csv"])
    run("radiance",jobs,3)
    for tag in ("radiance","radiance_score"):
        save(tag,[q for s in SCENES for q in read(ROOT/f"results/{tag}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        op,scene=sys.argv[1:]
        assert scene in SCENES
        {"build":build,"read":grade}[op](scene)
