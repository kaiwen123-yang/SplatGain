"""Fixed fields, one actual multi-view read for every coalition of three disjoint physical changes."""
import json
import sys
import os
import numpy as np
import torch
import cv2
from experiments.v7_map import ROOT,run,emit,read,sha,setup,MODES,PRIVATE
from experiments.v5_score import geometry,BATCH,probes,device
from experiments.v5_summary import verify_group
from splatgain.v7_barrier import replace_opacity
from splatgain.v7_lock import opacity
from splatgain.v5_wire import decode
from experiments.v7_revisit_parts_check import STAGE,ACTORS,MODELS,KEYS,SCENES

SOURCE=ROOT/"neighbors_route_11"


def packets(m,s):
    from experiments.eth_maps import planes
    folder=SOURCE/m/"maps"/s
    rows={q["arm"]:q for q in json.loads((folder/"sealed.json").read_text())}
    def blob(key):
        p=folder/(key+".sgx")
        assert sha(p)==rows[key]["field"]
        return p.read_bytes()
    n=rows["initial"]["points"]
    fields={}
    for actor in ACTORS:
        start=blob(actor+"_empty")
        x=opacity(start)
        assert (x[n:]==0).all()
        for policy in MODELS:
            end=blob(actor+"_"+policy)
            y=opacity(end)
            assert replace_opacity(start,y)==end
            old=np.arange(len(x))<n
            labels=np.where(old,np.where(y<x,1,2),4)
            for subset in range(8):
                name=actor,policy,subset
                v=np.where((labels&subset)>0,y,x).astype("u1")
                code=replace_opacity(start,v)
                assert (subset!=7 or code==end)and (subset!=0 or code==start)
                fields[name]=(planes(device(decode(code))),int((v!=x).sum()))
    return fields


def depth(cloud,ctx):
    import gsplat
    K,V,c,d,valid,edge,lines,lost=ctx
    h,w=c.shape[1:3]
    output,alpha,_=gsplat.rasterization(*cloud[:5],V,K,w,h,packed=False,eps2d=.09,near_plane=.05,
                   sh_degree=cloud[5] if len(cloud)>5 else None,
                   render_mode="RGB+ED",backgrounds=V.new_full((len(V),3),.05))
    output[lost]=0.
    z=torch.where(alpha[...,0]>=.5,output[...,3],0.).double()
    hit=(z>0)&valid
    diff=z-d
    return hit&(diff.abs()<=.1),hit&(diff<-.1),valid&~hit,hit&(diff.abs()<=.02)


@torch.inference_mode()
def experiment(m,s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.144)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    fields=packets(m,s)
    totals={name:torch.zeros(len(KEYS),device="cuda",dtype=torch.long)for name in fields}
    images=[]
    views=0
    def flush():
        ctx=geometry(images)
        valid=ctx[4]
        edge=ctx[5]
        for name,(cloud,_)in fields.items():
            good,near,missing,exact=depth(cloud,ctx)
            if name[-1]==0:
                before,front,lost=good,near,missing
            changes=(valid,good,near,missing,exact,good&~before,before&~good,near&~front,front&~near,
                     missing&~lost,lost&~missing,before&near,before&missing,(~good)&before&edge,
                     good&front,good&lost)
            totals[name]+=torch.stack([x.sum()for x in changes])
        images.clear()
    for q in probes(s):
        images.append(q)
        views+=1
        if len(images)==BATCH:
            flush()
        if views%120==0:
            print(m,s,views,torch.cuda.max_memory_allocated(),flush=True)
    if images:
        flush()
    reference={q["arm"]:q for q in read(SOURCE/m/f"results/panel_{s}.csv")}
    rows=[]
    for name,counters in totals.items():
        actor,policy,part=name
        q=dict(scene=s,mode=m,actor=actor,update=policy,subset=part,changed=fields[name][1],views=views,
               **dict(zip(KEYS,counters.tolist(),strict=True)))
        if part in (0,7):
            a=reference[actor+"_"+("empty"if not part else policy)]
            assert all(int(a[k])==q[k]for k in ("ok10","close","miss","valid","views","ok2")),(m,s,name)
        rows.append(q)
    emit.save(f"{STAGE}_{m}_{s}",rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        m,s=sys.argv[1:]
        assert m in MODES and s in PRIVATE
        experiment(m,s)
    else:
        verify_group(ROOT,"neighbors_route_11",20)
        tasks={m+"_"+s:(set(),"v7_revisit_parts",[m,s],[f"results/{STAGE}_{m}_{s}.csv"])
               for m in MODES for s in SCENES}
        run(STAGE,tasks,3)
        emit.save(STAGE,[r for m in MODES for s in SCENES for r in read(ROOT/f"results/{STAGE}_{m}_{s}.csv")])
