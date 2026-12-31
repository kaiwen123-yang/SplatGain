"""Same camera, same Gaussian evaluation, separate expected depth and range-band readouts."""
from collections import Counter
from itertools import islice
import math

import torch
from experiments.v5_score import geometry,ssim
from experiments.v8_store import parts,gpu
from experiments.v8_ray_compare import library,READS,counts,frozen_output
from experiments.v8_radiance import layers,projected
from experiments.v8_grade import join
from splatgain.v8_context import split
from splatgain import v8_unranged as light

MODES=("expected","band_ray")


def load(items,external=None):
    from experiments.v3h_render import scene
    fields={}
    for key,raw in items.items():
        if raw[:8]==light.MAGIC or raw[:8]==b"SG8DIR01":
            data,table=split(raw,"cuda")if raw[:8]==light.MAGIC else (raw,None)
            obj=layers(data)
            fields[key]=(tuple(g for g,_ in obj),obj,table)
        else:
            fields[key]=(tuple(gpu(g)for g in parts(raw)),None,None)
    if external is not None:
        assert "go"not in fields
        fields["go"]=(scene(external),None,None)
    return fields


def project(model,ctx,fn,ids):
    g,pair,table=model
    K,V,_,_,_,_,_,lost=ctx
    z,pic,_=frozen_output(g,ctx,fn)
    if pair is not None:
        left,right=projected(pair,V,K[0],480,640,lost)
        d,x=join(left,right,"mix_rgb")
        assert torch.equal(d,z[...,0].double())
        if table is not None:
            mass=light.mass(left,right)
            mass[lost]=0.
            x=light.apply(x,mass,ids,table)
        pic=(255.*x).clamp(0.,255.).byte()
    return z[...,[READS.index(a)for a in MODES]],pic


def image_score(ref,pic,valid,cnn):
    pred=pic.float().permute(0,3,1,2).contiguous()
    sq=(pred-ref).square().sum(1)
    return dict(sse=sq.sum(dtype=torch.double),valid_sse=(sq*valid).sum(dtype=torch.double),
                ssim=ssim(ref/255.,pred/255.).sum(),lpips=cnn(ref/127.5-1.,pred/127.5-1.).double().sum())


def formatted(geometry_totals,appearance,count,identity):
    out=[]
    for (a,m),g in geometry_totals.items():
        obs=appearance[a]
        out.append(dict(**identity,arm=a,reader=m,views=count,
                   **{k:int(v)for k,v in g.items()},sse=int(obs["sse"]),valid_sse=int(obs["valid_sse"]),
                   psnr=10.*math.log10(3*480*640*count*255**2/int(obs["sse"])),
                   known_psnr=10.*math.log10(3*int(g["valid"])*255**2/int(obs["valid_sse"])),
                   ssim=float(obs["ssim"])/count,lpips=float(obs["lpips"])/count))
    return out


@torch.inference_mode()
def measure(fields,stream,identity,*,batch_size=4):
    from experiments.v3o_controls import metric
    fn,cnn=library(),metric()
    geo={(a,m):Counter()for a in fields for m in MODES}
    colors={a:Counter()for a in fields}
    count=0
    while batch:=list(islice(stream,batch_size)):
        ctx=geometry(batch)
        K,V,rgb,d,valid,_,_,lost=ctx
        assert rgb.shape[1:]==(480,640,3)
        ref=rgb.float().permute(0,3,1,2).contiguous()
        ids=light.angular(K[0],torch.linalg.inv(V)[:,:3,:3],480,640)
        first={}
        for a,v in fields.items():
            z,pic=project(v,ctx,fn,ids)
            assert torch.isfinite(z).all() and ((z[...,0]>0.)==(z[...,1]>0.)).all()
            for m,est,q in zip(MODES,z.unbind(-1),counts(z,ctx),strict=True):
                hit=(est>0)&valid
                near=hit&(est.double()<d-.1)
                good=hit&((est.double()-d).abs()<=.1)
                if m not in first:
                    first[m]=(good,near)
                orig,front=first[m]
                q.update(fixed=(good&~orig).sum(),broken=(orig&~good).sum(),
                         added_near=(near&~front).sum(),removed_near=(front&~near).sum())
                geo[a,m].update(q)
            colors[a].update(image_score(ref,pic,valid,cnn))
        count+=len(batch)
    if not count:
        raise ValueError("empty evaluation stream")
    return formatted(geo,colors,count,identity)
