"""Batch readouts only after every candidate is sealed. Exact masks, same depth and visibility gates."""
from collections import Counter
import os
import sys
import math
import json
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_sources import TUM,ETH,SCAN,legacy,preload,read
from experiments.v5_data import PRIVATE,DEV,BANK
from experiments.v5_delivery import MAPS,ARMS
from experiments.v3h_stream_report import publish
from splatgain.v5_wire import decode
from splatgain.v3x_compact import unpack
from splatgain.v3af_shape import triples,paired
from experiments.v4_controls import save

SCORES=ROOT/"scores"
ALL=("compact",*ARMS)
BATCH=6


def probes(s):
    if s not in PRIVATE:
        from experiments.v4_read import samples
        for _,T,c,d,K,geo,ctx,obj in samples(s,"sensor" if s in ETH else "main" if s in SCAN else "symmetric"):
            yield T,c,d,K,geo,ctx[1],obj
    else:
        with legacy():
            from experiments.v3ai_score import refs,measurement,support,COR
            _,main,clock,K,X,order=refs(int(s[-1]))
        raw=COR/"indoor_check_1219/reference"
        missing=0
        for j,i in enumerate(order):
            c=measurement(raw/str(i),(480,640,3),"u1")
            z=measurement(raw/f"{i}.depth",(480,640),"<u2")
            geo=support(z)
            assert int(geo[0].sum())==int(clock[j]["valid"])
            d=z.astype("d")*.001
            missing+=not np.isfinite(X[i]).all()
            yield X[i],c,d,K,geo,{r:triples(d,r) for r in (3,7)},None
        assert missing==int(main["missing"])


def device(v):
    return torch.as_tensor(np.ascontiguousarray(v),device="cuda")


def ssim(a,b):
    # Identical 11-pixel sigma 1.5 valid window as splatgain.v3.metrics.ssim.
    n=a.shape[0]
    t=device(cv2.getGaussianKernel(11,1.5).astype("f"))
    stack=torch.cat([a,b,a*a,b*b,a*b],0).reshape(-1,1,*a.shape[2:])
    avg=F.conv2d(F.conv2d(stack,t.view(1,1,1,11)),t.view(1,1,11,1))
    x,y,xx,yy,xy=avg.reshape(5,n,-1).unbind()
    stat=((2*x*y+.0001)*(2*(xy-x*y)+.0009))/((x*x+y*y+.0001)*(xx-x*x+yy-y*y+.0009))
    return stat.mean(1,dtype=torch.float64)


def geometry(frames):
    xyz,colors,z,K,geo,shapes,objects=zip(*frames)
    valid=device(np.stack([v[0] for v in geo]))
    edge=np.zeros(tuple(valid.shape),bool)
    for i,q in enumerate(geo):
        edge[i][q[0]]=q[2]
    c=device(np.stack(colors))
    Z=device(np.stack(z)).double()
    absent=np.array([not np.isfinite(a).all()for a in xyz])
    V=device(np.linalg.inv(np.stack([np.eye(4) if b else a for a,b in zip(xyz,absent)])).astype("f"))
    intrinsic=device(np.stack(K).astype("f"))
    intrinsic[:,:2,2]+=.5
    lines={}
    h,w=z[0].shape
    for r in (3,7):
        for part in ("r","obj"):
            if part=="obj" and all(o is None for o in objects):
                continue
            ids=[]
            for j,g in enumerate(shapes):
                a=g[r]
                p=a.pivots[a.centers]
                v=p[:,None]+a.steps[:,None]*np.arange(-1,2)
                if part=="obj":
                    mask=objects[j].ravel()[v]
                    v=v[mask[:,1]&~mask[:,0]&~mask[:,2]]
                ids.append(v+j*h*w)
            idx=np.concatenate(ids)
            keys,inverse=np.unique(idx[:,1],return_inverse=True)
            inds=device(idx)
            lines[part+str(r)]=(inds,device(inverse.reshape(-1)),len(keys),Z.reshape(-1)[inds])
    return intrinsic,V,c,Z,valid,device(edge),lines,device(absent)


def score_batch(cloud,ctx,cnn,baseline):
    import gsplat
    K,V,c,d,valid,edge,lines,lost=ctx
    h,w=c.shape[1:3]
    output,alpha,_=gsplat.rasterization(*cloud[:5],V,K,w,h,packed=False,eps2d=.09,near_plane=.05,
                   sh_degree=cloud[5] if len(cloud)>5 else None,
                   render_mode="RGB+ED",backgrounds=V.new_full((len(V),3),.05))
    output[lost]=0
    rgb=(255*output[...,:3]).clamp(0,255).byte()
    z=torch.where(alpha[...,0]>=.5,output[...,3],0.).double()
    hit=(z>0)&valid
    diff=z-d
    good=hit&(diff.abs()<=.1)
    near=hit&(diff<-.1)
    if baseline is None:
        baseline=(good,near)
    b,front=baseline
    a=rgb.permute(0,3,1,2).contiguous().float()
    t=c.permute(0,3,1,2).contiguous().float()
    stats=dict(valid=valid.sum(),edge=edge.sum(),hits=hit.sum(),ok2=(hit&(diff.abs()<=.02)).sum(),
          ok10=good.sum(),close=near.sum(),miss=(valid&~hit).sum(),distant=(hit&(diff>.1)).sum(),
          edge10=(good&edge).sum(),abs_m=diff.abs()[hit].sum(),sse=(a-t).square().sum(dtype=torch.float64),
          ssim=ssim(t/255.,a/255.).sum(),lpips=cnn(t/127.5-1.,a/127.5-1.).double().sum(),
          gained=(good&~b).sum(),harmed=(b&~good).sum(),repaired=(good&front).sum(),new_front=(near&~front).sum())
    for r in ("r3","r7","obj3","obj7"):
        if r not in lines:
            stats[r+"_n"]=stats[r+"_hit"]=good.new_zeros((),dtype=torch.long)
            continue
        inds,inverse,n,target=lines[r]
        v=z.flatten()[inds]
        ok=((v>=.30)&(v<=8.)&((v-target).abs()<=.10)).all(1)
        firm=ok&((v[:,[0,2]]-v[:,1:2])>.1000001).all(1)
        included=ok.new_zeros(n,dtype=torch.int32)
        included.scatter_reduce_(0,inverse,firm.int(),"amax")
        stats[r+"_n"]=ok.new_tensor(n,dtype=torch.long)
        stats[r+"_hit"]=included.sum()
    return stats,baseline,rgb,z


def result(s,arm,v,views,channels,lost):
    q={k:(float(x) if k in ("abs_m","ssim","lpips")else int(x)) for k,x in v.items()}
    assert q["valid"]==sum(q[k] for k in ("ok10","close","distant","miss"))
    out=dict(scene=s,arm=arm,views=views,lost=lost,channels=channels,**q)
    out.update(net=q["gained"]-q["harmed"],psnr=10*math.log10(255**2*channels/q["sse"]),
          mae_cm=100*q["abs_m"]/q["hits"],lpips=q["lpips"]/views,ssim=q["ssim"]/views)
    for k in ("ok2","ok10","edge10","close","distant","miss"):
        n=q["edge" if k=="edge10" else "valid"]
        out[k+"_pct"]=100*q[k]/n if n else ""
    assert all(np.isfinite(x) for x in out.values() if isinstance(x,float))
    return out


def fields(s):
    from experiments.v3w_quality import planes
    group=json.loads((MAPS/s/"sealed.json").read_text())
    assert tuple(q["arm"]for q in group)==ARMS
    before=BANK/s/"seed.sg16"
    assert sha(before)==json.loads((BANK/s/"seal.json").read_text())["files"]["seed.sg16"]
    maps={"compact":planes(device(unpack(before.read_bytes())))}
    for q in group:
        arm=q["arm"]
        f=MAPS/s/(arm+".sgx")
        assert sha(f)==q["field"]
        maps[arm]=planes(device(decode(f.read_bytes())))
    return maps


@torch.inference_mode()
def score(s):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    preload()
    from experiments.v3o_controls import metric
    from splatgain.v3.metrics import ssim as old_ssim
    from experiments.eth_maps import draw
    cnn=metric()
    # Use exact FP32 convolutions and avoid cross-input normalization.
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    maps=fields(s)
    total={k:Counter()for k in maps}
    batch=[]
    size=views=lost=0
    records=[]
    def flush():
        nonlocal size,views,lost
        ctx=geometry(batch)
        base=None
        for a,cloud in maps.items():
            stat,base,rgb,z=score_batch(cloud,ctx,cnn,base)
            if views==0 and a in ("compact","joint_11") and not bool(ctx[-1][0]):
                T,c,d,K,geo,tri,obj=batch[0]
                cp=rgb[0].cpu().numpy()
                first=old_ssim(c.astype("f")/255.,cp.astype("f")/255.)
                new=float(ssim(ctx[2][:1].permute(0,3,1,2).float()/255.,rgb[:1].permute(0,3,1,2).float()/255.)[0])
                assert abs(first-new)<2.e-5,(first,new)
                low=geometry(batch[:1])
                probe,_,c0,d0=score_batch(cloud,low,cnn,None)
                assert torch.equal(rgb[0],c0[0]) and torch.equal(z[0],d0[0])
                for r in (3,7):
                    assert int(probe["r"+str(r)+"_hit"])==paired(tri[r],d0[0].cpu().numpy(),relaxed=False)["three_shape"]
            for k,v in stat.items():
                total[a][k]=total[a][k]+v
        views+=len(batch)
        size+=ctx[2].numel()
        lost+=int(ctx[-1].sum())
        if views%60==0:
            print(s,views,torch.cuda.max_memory_allocated())
        batch.clear()
    for query in probes(s):
        batch.append(query)
        if len(batch)==BATCH:
            flush()
    if batch:
        flush()
    rows=[result(s,k,v,views,size,lost)for k,v in total.items()]
    assert all(r["ok10"]-rows[0]["ok10"]==r["net"] for r in rows)
    save("panel_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        score(sys.argv[1])
    else:
        seal=json.loads((ROOT/"receipts/fields.json").read_text())
        assert len(seal["done"])==len(DEV) and not seal["failed"]
        run("panels",{s:(set(),"v5_score",[s],["results/panel_"+s+".csv"])for s in DEV},6)
