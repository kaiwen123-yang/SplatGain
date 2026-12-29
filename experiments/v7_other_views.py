"""Keep the selected writers and field proposals fixed. Check all other writes before accepting an update."""
import json
import sys
import os
import numpy as np
import torch
from experiments.v7_map import ROOT,run,read,emit,source,setup,MODES,sha
from experiments.v7_real_packets import selection,split
from experiments.v7_revisit_parts import SOURCE,ACTORS,SCENES,depth,probes,geometry,BATCH,device,decode
from experiments.v5_summary import verify_group
from splatgain.v7_lock import opacity
from splatgain.v7_revisit import collect
from splatgain.v7_other_views import policies
from splatgain.v7_barrier import replace_opacity,interval
from experiments.v7_other_check import STAGE,OPTIONS


def inputs(s,m,actor):
    directory=SOURCE/m/"maps"/s
    rows={q["arm"]:q for q in json.loads((directory/"sealed.json").read_text())}
    start=rows["initial"]["points"]
    def readout(name):
        p=directory/(actor+"_"+name+".sgx")
        assert sha(p)==rows[actor+"_"+name]["field"]
        return p.read_bytes()
    a,f,b=map(readout,("empty","full","safe"))
    x,y,z=map(opacity,(a,f,b))
    assert replace_opacity(a,y)==f and replace_opacity(a,z)==b and (x[start:]==0).all()
    return a,x,y,z,start


def location(s,m,actor):
    return ROOT/STAGE/m/s/(actor+".npz")


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    c,z,k,T,_=source(s,m)
    fold=split(s,len(T))
    keep=np.ones(len(fold),dtype=bool)
    keep[selection(fold)]=False
    assert not keep[selection(fold)].any()and int(keep.sum())==len(T)-18
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c[keep],device=d.device)
    for actor in ACTORS:
        code,start,target,prior,n=inputs(s,m,actor)
        x,y,prev=[torch.tensor(t,device=d.device)for t in (start,target,prior)]
        stats=collect(code,x,y,k,T[keep],d[keep],rgb,fold[keep])
        flags=policies(stats,x,y,prev,n)
        result=dict(empty=start,full=target,safe=prior)
        for name,w in flags.items():
            result[name]=(x.float()+w.float()*(y.float()-x.float())).round().byte().cpu().numpy()
        for name in ("lower_guard","guard"):
            v=result[name]
            envelope=replace_opacity(code,np.maximum(start,v))
            out=interval(envelope,start,v,k,T,d,modes=("coverage","ten"),batch=4)
            for tag,(mask,_)in out.items():
                result[name+"_"+tag]=mask
        assert tuple(result)==OPTIONS
        p=location(s,m,actor)
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.with_suffix(".part").open("wb")as stream:
            np.savez_compressed(stream,**result)
        p.with_suffix(".part").replace(p)
        print(s,m,actor,len(start),int(keep.sum()),torch.cuda.max_memory_allocated(),flush=True)


@torch.inference_mode()
def score(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    from experiments.eth_maps import planes
    cache={}
    changes={}
    for actor in ACTORS:
        a,x,y,z,n=inputs(s,m,actor)
        with np.load(location(s,m,actor))as masks:
            assert tuple(masks.files)==OPTIONS
            for name in OPTIONS:
                v=masks[name]
                assert v.shape==x.shape and (v>=np.minimum(x,y)).all()and (v<=np.maximum(x,y)).all()
                mask=(actor,name)
                # All edits use the same serialized coordinates, colour and shape.
                g=decode(replace_opacity(a,v))
                cache[mask]=planes(device(g))
                changes[mask]=dict(lower=int((v<x).sum()),raised=int((v[:n]>x[:n]).sum()),birth=int((v[n:]>0).sum()))
    batch=[]
    keys=("valid","ok10","ok2","miss","close","repaired","damaged","lost","covered","new_close","cleared","edge_loss")
    totals={k:torch.zeros(len(keys),device="cuda",dtype=torch.long)for k in cache}
    def flush():
        ctx=geometry(batch)
        for key,cloud in cache.items():
            good,front,missing,fine=depth(cloud,ctx)
            if key[1]=="empty":
                ref,near,hole=good,front,missing
            masks=(ctx[4],good,fine,missing,front,good&~ref,ref&~good,missing&~hole,hole&~missing,
                   front&~near,near&~front,ctx[5]&ref&~good)
            totals[key]+=torch.stack([t.sum()for t in masks])
        batch.clear()
    for j,q in enumerate(probes(s)):
        batch.append(q)
        if len(batch)==BATCH:
            flush()
        if (j+1)%120==0:
            print(m,s,j+1,torch.cuda.max_memory_allocated(),flush=True)
    if batch:
        flush()
    data=[dict(scene=s,mode=m,actor=k[0],rule=k[1],**changes[k],**dict(zip(keys,t.tolist(),strict=True)))
          for k,t in totals.items()]
    emit.save(f"{STAGE}_{m}_{s}",data)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        op,m,s=sys.argv[1:]
        assert s in SCENES and m in MODES and op in ("build","score")
        (build if op=="build"else score)(s,m)
    else:
        verify_group(ROOT,"revisit_parts",6)
        tasks={}
        for m in MODES:
            for s in SCENES:
                tag=m+"_"+s
                tasks["make_"+tag]=(set(),"v7_other_views",["build",m,s],
                              [str(location(s,m,k).relative_to(ROOT))for k in ACTORS])
        done=set(tasks)
        for m in MODES:
            for s in SCENES:
                tag=m+"_"+s
                tasks["read_"+tag]=(done,"v7_other_views",["score",m,s],[f"results/{STAGE}_{tag}.csv"])
        run(STAGE,tasks,3)
        emit.save(STAGE,[v for m in MODES for s in SCENES for v in read(ROOT/f"results/{STAGE}_{m}_{s}.csv")])
