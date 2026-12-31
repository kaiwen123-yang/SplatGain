"""Isolate colour compositing on immutable maps. No map or pose can be edited here."""
from collections import Counter
from itertools import islice
import math
import os
import sys

import torch
from experiments.v4_queue import ROOT,run
from experiments.v4_controls import save
from experiments.v4_sources import read,TUM
from experiments.v5_score import probes,geometry,ssim
from experiments.v8_data import LAPS
from experiments.v8_store import init
from experiments.v8_grid import MAIN,WIDTHS,files,key,targets,slots
from experiments.v8_radiance import projected,layers,read_files
from experiments.v8_color_surface import field
from experiments.v8_grade import join
from splatgain.v8_composite import colours

ICL={(key(*args),w):args for args in MAIN for w in WIDTHS}
CASES=tuple(ICL)+tuple((s,160) for s in (*TUM,*LAPS))
RULES=("mix","old","new","conditional","union","over","missing","mass")
ZONES=("both_close","both_split","old_only","new_only","empty","lost")


def inputs(s,w):
    if (s,w) in ICL:
        args=ICL[s,w]
        _,_,payload=files(args,w,4)
        q,=[v for v in read(ROOT/"results/grid_read.csv") if (v["scene"],v["arm"],v["reader"],
             v["width"],v["spacing"])==(s,"vector","expected",str(w),"4")]
        return layers(payload),q,(v[0]for v in targets(args[0],slots(args[0])[1])),4
    if s in TUM:
        pair,q=field(s,"odds","1")
        return pair,q,iter(probes(s)),4
    assert s in LAPS
    pair=next(p for name,p,mode in read_files(s)if name=="unit_3"and mode=="live")
    q,=[v for v in read(ROOT/"results/radiance_score.csv") if v["scene"]==s and v["arm"]=="unit_3"]
    return pair,q,iter(probes(s)),3


def masks(old,new,lost):
    a,b=old[0]>0.,new[0]>0.
    close=(old[0]-new[0]).abs()<=.10
    missing=lost[:,None,None].expand_as(a)
    return a&b&close,a&b&~close,a&~b,b&~a,~(a|b|missing),missing


@torch.inference_mode()
def test(s,w,publish=True,limit=None):
    from experiments.v3o_controls import metric
    init()
    pair,q,samples,b=inputs(s,w)
    cnn=metric()
    fields={a:Counter() for a in RULES}
    bins={k:Counter()for k in ZONES}
    views=channels=0
    direct=Counter()
    if limit is not None:
        assert not publish
        samples=islice(samples,limit)
    while batch:=list(islice(samples,b)):
        k,v,c,d,valid,edge,_,lost=geometry(batch)
        ref=c.float().permute(0,3,1,2).contiguous()
        old,new=projected(pair,v,k[0],*d.shape[1:],lost)
        z,rgb=join(old,new,"mix_rgb")
        direct.update(dict(valid=valid.sum(),ok10=(valid&(z>0.)&((z-d).abs()<=.10)).sum()))
        # All choices depend only on the two rasterized fields.
        images=dict(colours(old,new))
        assert tuple(images)==RULES and torch.equal(images["mix"],rgb)
        areas=dict(zip(ZONES,masks(old,new,lost),strict=True))
        for name,u in areas.items():
            bins[name].update(dict(pixels=u.sum(),edges=(u&edge).sum(),valid=(u&valid).sum()))
        for arm,x in images.items():
            pred=(255.*x).clamp(0.,255.).byte().float().permute(0,3,1,2).contiguous()
            error=(ref-pred).square().sum(1)
            fields[arm].update(dict(sse=error.sum(dtype=torch.double),edge_sse=(error*edge).sum(dtype=torch.double),
                    ssim=ssim(ref/255.,pred/255.).sum(),
                    lpips=cnn(ref/127.5-1.,pred/127.5-1.).double().sum()))
            for name,u in areas.items():
                bins[name][arm]+=(error*u).sum(dtype=torch.double)
        views+=len(v)
        channels+=c.numel()
    rows=[dict(scene=s,width=w,arm=k,views=views,channels=channels,valid=int(direct["valid"]),ok10=int(direct["ok10"]),
               sse=int(v["sse"]),edge_sse=int(v["edge_sse"]),psnr=10.*math.log10(channels*255**2/int(v["sse"])),
               ssim=float(v["ssim"])/views,lpips=float(v["lpips"])/views) for k,v in fields.items()]
    regions=[dict(scene=s,width=w,region=k,**{n:int(t)for n,t in counter.items()})for k,counter in bins.items()]
    for row in rows:
        assert row["sse"]==sum(t[row["arm"]]for t in regions)
    assert sum(r["pixels"] for r in regions)*3==channels
    if limit is None:
        for k in ("views","channels","valid","ok10","sse"):
            assert rows[0][k]==int(q[k]),(s,k,rows[0][k],q[k])
    if publish:
        save("composite_"+s+"_"+str(w),rows)
        save("composite_regions_"+s+"_"+str(w),regions)
    print(s,w,views,len(rows),len(regions),flush=True)
    return rows,regions


def queue():
    for k in ("grid","color_clock","radiance"):
        assert (ROOT/f"receipts/{k}.exit").read_text().strip()=="0"
    jobs={}
    names=("composite","composite_regions")
    for s,w in CASES:
        tag=s+"_"+str(w)
        jobs[tag]=(set(),"v8_composite",[s,str(w)],[f"results/{a}_{tag}.csv"for a in names])
    run("composite",jobs,4)
    for a in names:
        save(a,[t for s,w in CASES for t in read(ROOT/f"results/{a}_{s}_{w}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        _,s,w=sys.argv
        assert (s,int(w))in CASES
        test(s,int(w))
