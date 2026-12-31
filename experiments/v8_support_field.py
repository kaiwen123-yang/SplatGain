"""Re-encode physical support on the exact two layers of the registered full-grid fields."""
from collections import Counter
from itertools import islice
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from experiments.v4_queue import ROOT,atomic,run,sha
from experiments.v4_sources import TUM,read
from experiments.v4_controls import save
from experiments.v5_score import probes,geometry,ssim
from experiments.v8_layers import CASES,READERS
from experiments.v8_composite import ICL,inputs
from experiments.v8_grid import files,get_inputs
from experiments.v8_real_grid import frames,reopen
from experiments.v8_condition_data import source
from experiments.v8_radiance import layers,draw
from experiments.v8_ray_compare import library,frozen_output,READS,counts
from experiments.v8_store import init,gpu
from splatgain.v8_radiance import unpack
from splatgain.v8_support import METHODS,gather,parameters,edited,rewrite

SOURCE=Path(__file__).resolve().parents[1]/"src/splatgain/native/v8_support.cu"
HOME=ROOT/"support_field"
LIB=HOME/"tangent.so"


def compile_lib():
    HOME.mkdir(exist_ok=False)
    subprocess.run(["nvcc","-arch=sm_120","-std=c++17","-O3","-shared","-Xcompiler","-fPIC",
                    str(SOURCE),"-o",str(LIB)],check=True)
    atomic(HOME/"module.json",dict(module=sha(LIB),source=sha(SOURCE)))


def origin(s,w,writing=True):
    if s in TUM:
        raw=reopen(s,w)["vector"]
        if writing:
            t,c,z,k,stamp=frames(s,w)
    elif (s,w)in ICL:
        _,_,raw=files(ICL[s,w],w,4)
        if writing:
            t,c,z,k=get_inputs(ICL[s,w],w)
    else:
        root=ROOT/"radiance"/s
        item,=[v for v in json.loads((root/"sealed.json").read_text())if v["arm"]=="unit_3"]
        p=root/"unit_3.bin"
        assert sha(p)==item["field"]
        raw=p.read_bytes()
        if writing:
            _,c,z,k,t,_,_=source(s)
    if not writing:
        return raw
    assert len(t)==len(z)==len(c)and z.shape[2]==w
    return raw,(t,z,k)


@torch.inference_mode()
def build(s,w,publish=True,lib=LIB):
    init()
    if publish:
        assert lib==LIB and json.loads((HOME/"module.json").read_text())==dict(module=sha(lib),source=sha(SOURCE))
    raw,(t,z,k)=origin(s,w)
    before,colour=unpack(raw)
    pair=tuple(gpu(g)for g in before)
    values=gather(torch.cat(pair),t,z,k,lib)
    assert (values[:,2]+values[:,3]<=len(t)).all()
    params=tuple(parameters(g,e)for g,e in zip(pair,values.split([len(g)for g in pair]),strict=True))
    tag=f"{s}_{w}"
    folder=HOME/tag
    if publish:
        folder.mkdir(exist_ok=False)
    records=[]
    payloads={}
    ledger={}
    for mode in METHODS:
        output=[edited(g,x,mode).cpu().numpy()for g,x in zip(pair,params,strict=True)]
        data,clipped=rewrite(raw,output)
        if mode=="unchanged":
            assert data==raw and clipped==0
        after,extra=unpack(data)
        assert all(np.array_equal(x,y)for x,y in zip(colour,extra,strict=True))
        assert all(np.array_equal(x[:,11:],y[:,11:]) and np.array_equal(x[:,9],y[:,9]) for x,y in zip(before,after,strict=True))
        base=np.vstack(before)
        now=np.vstack(after)
        moved=np.linalg.norm(now[:,:3]-base[:,:3],axis=1)
        rate=np.prod(now[:,7:9].astype("d")/base[:,7:9],axis=1)
        r=dict(scene=s,width=w,arm=mode,writes=len(t),points=len(base),size=len(data),clipped=clipped,
               supported=int((values[:,2]>0).sum()),disputed=int((values[:,8:].sum(1)>0).sum()),
               moved=int((moved>0.).sum()),shift_mm=float(1000.*moved.mean()),max_mm=float(1000.*moved.max()),
               rotated=int((base[:,3:7]!=now[:,3:7]).any(1).sum()),
               resized=int((base[:,7:9]!=now[:,7:9]).any(1).sum()),area=float(rate.mean()),
               opacity=int((base[:,10]!=now[:,10]).sum()),
               optical=float((now[:,10]*rate).sum()/base[:,10].astype("d").sum()))
        records.append(r)
        if publish:
            if mode!="unchanged":
                p=folder/(mode+".bin")
                with p.open("xb")as file:
                    file.write(data)
                assert data==p.read_bytes()
                ledger[mode]=dict(file=sha(p),length=len(data))
        else:
            payloads[mode]=data
    if publish:
        from hashlib import sha256
        atomic(folder/"record.json",dict(original=sha256(raw).hexdigest(),ledger=ledger))
        save("support_field_"+tag,records)
    print(s,w,records[-2],flush=True)
    return payloads


def buffers(s,w):
    from hashlib import sha256
    src=origin(s,w,False)
    folder=HOME/f"{s}_{w}"
    saved=json.loads((folder/"record.json").read_text())
    assert sha256(src).hexdigest()==saved["original"]and set(saved["ledger"])==set(METHODS[1:])
    out={"unchanged":src}
    for k in METHODS[1:]:
        entry=saved["ledger"][k]
        path=folder/(k+".bin")
        assert entry["file"]==sha(path)and entry["length"]==len(src)==path.stat().st_size
        out[k]=path.read_bytes()
    return out


@torch.inference_mode()
def grade(s,w,payloads=None,limit=None):
    from experiments.v3o_controls import metric
    init()
    fn=library()
    cnn=metric()
    publish=payloads is None
    if publish:
        assert limit is None
        payloads=buffers(s,w)
    if s in TUM:
        samples=iter(probes(s))
        b=4
        q,=[r for r in read(ROOT/"results/real_grid_read.csv") if r["scene"]==s and r["width"]==str(w)
            and r["arm"]=="vector" and r["reader"]=="expected"]
    else:
        _,q,samples,b=inputs(s,w)
    samples=islice(samples,limit)
    models={k:layers(payloads[k])for k in METHODS}
    photo={k:Counter()for k in METHODS}
    geo={(k,m):Counter()for k in METHODS for m in READERS}
    views=0
    while batch:=list(islice(samples,b)):
        ctx=geometry(batch)
        K,V,c,d,valid,edge,_,missing=ctx
        ref=c.float().permute(0,3,1,2).contiguous()
        for k,pair in models.items():
            depths,_,_=frozen_output(tuple(g for g,q in pair),ctx,fn)
            z,col=draw(pair,V,K[0],480,640,missing)
            assert torch.equal(z,depths[...,0].double())
            subset=depths[...,[READS.index(m)for m in READERS]]
            if k=="unchanged":
                initial=subset.clone()
            for i,(m,x)in enumerate(zip(READERS,counts(subset,ctx),strict=True)):
                y=subset[...,i].double()
                a=initial[...,i].double()
                hit=(y>0.)&((y-d).abs()<=.10)&valid
                prior=(a>0.)&((a-d).abs()<=.10)&valid
                added=(y>0.)&(y<d-.10)&~((a>0.)&(a<d-.10))&valid
                x.update(fixed=(hit&~prior).sum(),broken=(prior&~hit).sum(),added_close=added.sum())
                geo[k,m].update(x)
            pred=(col*255.).clamp(0,255).byte().float().permute(0,3,1,2).contiguous()
            err=(pred-ref).square().sum(1)
            photo[k].update(dict(sse=err.sum(dtype=torch.double),valid_sse=(err*valid).sum(dtype=torch.double),
                  edge_sse=(err*edge).sum(dtype=torch.double),ssim=ssim(ref/255.,pred/255.).sum(),
                  lpips=cnn(ref/127.5-1.,pred/127.5-1.).double().sum()))
        views+=len(batch)
    rows=[]
    for (k,m),g in geo.items():
        v=photo[k]
        r=dict(scene=s,width=w,arm=k,reader=m,views=views,**{a:int(x) for a,x in g.items()},
               **{a:int(v[a])for a in ("sse","valid_sse","edge_sse")},
               psnr=10*math.log10(3*480*640*views*255**2/int(v["sse"])),
               known_psnr=10*math.log10(3*int(g["valid"])*255**2/int(v["valid_sse"])),
               ssim=float(v["ssim"])/views,lpips=float(v["lpips"])/views)
        rows.append(r)
        if k=="unchanged" and m=="expected"and limit is None:
            for a in ("views","valid","ok10","sse"):
                assert r[a]==int(q[a]),(s,w,a,r[a],q[a])
    if publish:
        save(f"support_read_{s}_{w}",rows)
    print("graded",s,w,views,len(rows),flush=True)
    return rows


def queue():
    assert (ROOT/"receipts/layers.exit").read_text().strip()=="0"
    for name in ("support_field","support_field_read"):
        if (ROOT/f"results/{name}.csv").exists():
            raise FileExistsError("existing field aggregate")
    jobs={"module":(set(),"v8_support_field",["module"],["support_field/tangent.so","support_field/module.json"])}
    for s,w in CASES:
        tag=f"{s}_{w}"
        names=[f"support_field/{tag}/{k}.bin"for k in METHODS[1:]]
        jobs["write_"+tag]=({"module"},"v8_support_field",["build",s,str(w)],names+[
              f"support_field/{tag}/record.json",f"results/support_field_{tag}.csv"])
    upstream=set(jobs)
    for s,w in CASES:
        tag=f"{s}_{w}"
        jobs["read_"+tag]=(upstream,"v8_support_field",["grade",s,str(w)],[f"results/support_read_{tag}.csv"])
    run("support_field",jobs,4)
    for a in ("support_field","support_read"):
        name="support_field_read" if a=="support_read" else a
        save(name,[r for s,w in CASES for r in read(ROOT/f"results/{a}_{s}_{w}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1:]==["module"]:
        compile_lib()
    else:
        _,cmd,s,w=sys.argv
        assert (s,int(w))in CASES
        {"build":build,"grade":grade}[cmd](s,int(w))
