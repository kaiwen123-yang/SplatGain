"""Read identical Gaussian files with alternative per-ray estimators. The file and masks are fixed."""
from collections import Counter
from contextlib import contextmanager
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F
from experiments.v4_queue import ROOT,sha,run
from experiments.v4_controls import save
from experiments.v4_sources import read,TUM
from experiments.v5_score import geometry,probes
from experiments.v8_store import V7,parts,baseline,gpu,init,original
from experiments.v8_residual_map import HOME,SCENES
from experiments.v8_contact_data import VALID,CHECK,queries
from experiments.v8_data import LAPS
from experiments.v8_extra import SITES,recorded
from splatgain.v5_wire import decode
from splatgain.v8_ray_depth import READS,kernel,read as depth_read,combine
from splatgain.v8_profiles import resolve

SOURCE=Path(__file__).resolve().parents[1]/"src/splatgain/native/v8_ray_depth.cu"
PAIRS=(tuple((s,"odds")for s in SCENES)
       +tuple((s,"object")for s in CHECK)
       +tuple((s,k)for s in LAPS for k in ("initial","dual","polished"))
       +tuple((s,f"{kind}_{j}")for s in TUM for j in range(4)for kind in ("odds","go")))


def library():
    path=ROOT/"tmp"/("depth-"+sha(SOURCE)[:24]+"-120.so")
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.is_file():
            part=path.with_suffix(".tmp")
            subprocess.run(["nvcc","-arch=sm_120","-O3","-std=c++17","-Xcompiler","-fPIC",
                            "-shared",str(SOURCE),"-o",str(part)],check=True)
            part.replace(path)
    return kernel(path)


def sealed(folder,name):
    v,=[r for r in json.loads((folder/"sealed.json").read_text())if r["arm"]==name]
    p=folder/(name+".bin")
    assert sha(p)==v["field"] and p.stat().st_size==v["size"]
    return p.read_bytes()


def maps(s,kind):
    from experiments.v8_table import open_field
    if kind.startswith(("odds_","go_")):
        from experiments import v7_cycle
        from experiments.v3h_render import scene
        arm,j=kind.split("_")
        rec,=[r for r in read(ROOT/"results/deployment.csv")
              if r["scene"]==s and r["arm"]==arm and r["rep"]==j]
        root=ROOT/"deployment"/j/arm
        path=v7_cycle.artifact(root/s,"go")if arm=="go"else root/f"{int(rec['position']):04d}"/"field.bin"
        assert sha(path)==rec["map_id"]
        fields=scene(path) if arm=="go"else tuple(gpu(g)for g in parts(path.read_bytes()))
        src,arm="deployment_score",kind
    elif kind=="object":
        fields=open_field(sealed(ROOT/"color_fit"/s,"joint_11__plain4"))
        src,arm="color_read","joint_11__plain4"
    elif kind=="odds":
        fields=tuple(gpu(g)for g in parts(sealed(HOME/s,"odds_11")))
        src,arm="residual_score","odds_11"
    elif kind=="initial":
        fields=(gpu(decode(original(s[-1]))),)
        src,arm="ray_panel","map"
    else:
        buf=(baseline(s[-1])if kind=="dual" else sealed(ROOT/"horizon/small_pose"/s[-1],"n2304"))
        fields=tuple(gpu(g)for g in parts(buf))
        src,arm="ray_panel","separate"if kind=="dual"else"small2304"
    ref,=[r for r in read(ROOT/f"results/{src}.csv")if r["scene"]==s and r["arm"]==arm]
    return fields,ref


@contextmanager
def samples(s,kind):
    if s in SITES and kind=="odds":
        from experiments import v7_unseal
        work=ROOT/"ray_depth"/"queries"/s
        (work/"results").mkdir(parents=True,exist_ok=True)
        with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=work):
            yield iter(v7_unseal.probes(s))
        summary,=[v for v in read(V7/"results/fresh_queries.csv")if v["scene"]==s]
        assert summary["hash"]==json.loads((work/"results"/(s+".json")).read_text())["hash"]
    else:
        yield iter(queries(s)if s in VALID else probes(s))


def frozen_output(clouds,ctx,fn):
    K,V,c,_,_,_,_,lost=ctx
    assert torch.equal(K[:1].expand_as(K),K)
    if len(clouds)==6:
        # The original SH renderer owns colour. Alternative geometry is computed
        # from exactly its positions, rotations, opacities and scales.
        from experiments.v8_panel import dot
        ref,rgb=dot(clouds,ctx,"standard")
        p,q,s,o,sh,_=clouds
        g=torch.cat([p,q,s,o[:,None],sh[:,0]],1)
        z,_,_,diag=depth_read(g,V,K[0],c.shape[1],c.shape[2],fn)
        z[lost]=0.
        assert torch.equal(z[...,0].double(),ref)
        return z,rgb,diag
    entries=[depth_read(g,V,K[0],c.shape[1],c.shape[2],fn)for g in clouds]
    if len(entries)==2:
        return combine(*entries,lost)
    for d,rgb,a,_ in entries:
        d[lost]=0.
        rgb[lost]=0.
        a[lost]=0.
    base,color,_,stats=entries[0]
    if len(entries)==1:
        return base,(color*255.).clamp(0,255).byte(),stats
    # Use the original branch decisions for every estimator, including the support
    # layer. The colour result therefore has to match the signed file exactly.
    values=[(z[...,0].double(),rgb,a)for z,rgb,a,_ in entries]
    z0,zn,zf=[item[0]for item in values]
    observed=(zn>0)&((z0==0)|(z0>=zn-.1))
    closest=-F.max_pool2d(-torch.where(observed,zn,torch.inf)[:,None],7,1,3)[:,0]
    rear=(zf>0)&(zf>closest+.10)&((z0==0)|((z0>=closest-.10)&(z0<zf-.03)))
    z=torch.where(observed[...,None],entries[1][0],torch.where(rear[...,None],entries[2][0],base))
    reference,rgb=resolve(*values,"near")
    assert torch.equal(z[...,0].double(),reference)
    checks=torch.stack([item[-1]for item in entries])
    return z,(255.*rgb).clamp(0,255).byte(),torch.cat((checks[:,:2].amax(0),checks[:,2:].sum(0)))


def counts(z,ctx):
    _,_,_,d,valid,edge,lines,_=ctx
    results=[]
    ref=None
    for v in z.unbind(-1):
        x=v.double()
        hit=(x>0)&valid
        err=x-d
        good=hit&(err.abs()<=.10)
        if ref is None:
            ref=good
        stats=dict(valid=valid.sum(),hits=hit.sum(),miss=(valid&~hit).sum(),ok10=good.sum(),
                   ok2=(hit&(err.abs()<=.02)).sum(),close=(hit&(err<-.10)).sum(),
                   distant=(hit&(err>.10)).sum(),gain=(good&~ref).sum(),harm=(ref&~good).sum(),
                   edge10=(good&edge).sum(),edge=edge.sum(),long_n=(valid&(d>=4.)).sum(),
                   long_hit=(good&(d>=4.)).sum())
        for key in ("r3","r7","obj3","obj7"):
            if key not in lines:
                stats[key+"_n"]=stats[key+"_hit"]=stats["valid"].new_zeros(())
                continue
            ix,inv,n,truth=lines[key]
            q=x.reshape(-1)[ix]
            include=((q>=.30)&(q<=8.)&((q-truth).abs()<=.1)).all(1)
            peak=((q[:,[0,2]]-q[:,1:2])>.1000001).all(1)
            ticks=q.new_zeros((n,),dtype=torch.int32)
            ticks.scatter_reduce_(0,inv,(include&peak).int(),"amax")
            stats[key+"_n"]=stats["valid"].new_tensor(n)
            stats[key+"_hit"]=ticks.sum()
        results.append(stats)
    return results


@torch.inference_mode()
def validate(s,kind):
    assert (s,kind)in PAIRS
    init()
    fn=library()
    fields,prior=maps(s,kind)
    totals=[Counter()for _ in READS]
    summary=[]
    views=0
    sse=torch.zeros((),device="cuda",dtype=torch.float64)
    with samples(s,kind)as stream:
        while True:
            batch=list(itertools.islice(stream,4))
            if not batch:
                break
            views+=len(batch)
            ctx=geometry(batch)
            z,rgb,stats=frozen_output(fields,ctx,fn)
            sse+=(rgb.float()-ctx[2].float()).square().sum(dtype=torch.float64)
            assert torch.isfinite(z).all() and ((z>0)==(z[...,:1]>0)).all()
            for total,result in zip(totals,counts(z,ctx),strict=True):
                total.update(result)
            summary.append(stats)
    d=torch.stack(summary)
    audit=dict(scene=s,field=kind,views=views,sse=int(sse),max_depth=float(d[:,0].max()),
               max_alpha=float(d[:,1].max()),err_depth=float(d[:,2].sum()),err_alpha=float(d[:,3].sum()),
               samples=int(d[:,4].sum()),depth_gt_mm=int(d[:,5].sum()),alpha_gt_milli=int(d[:,6].sum()))
    assert views==int(prior["views"])and audit["sse"]==int(prior["sse"])
    assert math.isfinite(audit["err_depth"])and audit["err_depth"]<.00001*audit["samples"]
    out=[]
    for k,values in zip(READS,totals,strict=True):
        r={q:int(x)for q,x in values.items()}
        if k=="expected":
            for key in ("valid","hits","ok2","ok10","miss","close","distant","edge10","r3_hit","r7_hit","obj3_hit","obj7_hit"):
                assert r[key]==int(prior[key]),(s,kind,key,r[key],prior[key])
        assert r["miss"]==int(prior["miss"])
        assert r["ok10"]-int(prior["ok10"])==r["gain"]-r["harm"]
        assert r["valid"]==r["ok10"]+r["miss"]+r["close"]+r["distant"]
        out.append(dict(scene=s,field=kind,method=k,views=views,**r))
    save(f"depth_audit_{s}_{kind}",[audit])
    save(f"depth_modes_{s}_{kind}",out)


def queue():
    jobs={"synthetic":(set(),"v8_ray_compare",["synthetic"],["results/depth_synthetic.csv"])}
    for s,kind in PAIRS:
        jobs[kind+"_"+s]=({"synthetic"},"v8_ray_compare",[s,kind],
              [f"results/depth_{name}_{s}_{kind}.csv"for name in ("audit","modes")])
    run("depth_modes",jobs,3)
    for tag in ("depth_audit","depth_modes"):
        save(tag,[r for s,kind in PAIRS for r in read(ROOT/f"results/{tag}_{s}_{kind}.csv")])


@torch.inference_mode()
def synthetic():
    init()
    fn=library()
    K=gpu([[60,0,8.5],[0,60,8.5],[0,0,1]])
    views=torch.eye(4,device="cuda").repeat(2,1,1)
    fields=gpu([[0,0,1,1,0,0,0,.06,.06,.01,.25,1,0,0],
                [0,0,2,1,0,0,0,.06,.06,.01,.8,0,1,0]])
    v,_,a,stats=depth_read(fields,views,K,17,17,fn)
    q=v[0,8,8]
    assert abs(float(a[0,8,8])-.85)<1.e-5
    assert abs(float(q[0])-1.45/.85)<1.e-5 and (q[2:]-2.).abs().max()<1.e-5
    assert torch.equal(v[0],v[1])and stats[0]<1.e-5
    single=fields[1:].contiguous().clone()
    single[0,3]=math.cos(.32)
    single[0,5]=math.sin(.32)
    v,_,_,stats=depth_read(single,views,K,17,17,fn)
    centre=v[0,8,9]
    dx=1./60.
    x,z=math.cos(.64),math.sin(.64)
    u=(x*dx-z)/.06
    w=(z*dx+x)/.01
    answer=(u*(-2*z/.06)+w*(2*x/.01))/(u*u+w*w)
    assert abs(float(centre[1])-answer)<1.e-5 and abs(float(centre[0])-2.)<1.e-5
    save("depth_synthetic",[dict(centre=float(q[0]),two_mode=float(q[6]),
          inclined=float(centre[1]),analytic=answer,max_error=float(stats[0]))])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="synthetic":
        synthetic()
    else:
        validate(*sys.argv[1:])
