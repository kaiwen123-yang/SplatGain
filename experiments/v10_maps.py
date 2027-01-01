"""Build actual independent fields and check held writing views only after sealing."""
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from experiments.v10_protocol import (CASES, TUM, SYNTH, LAPS, run_root, seal, verify,
                                      write_table, digest)
from experiments.v8_store import ROOT, init, gpu, COR, read, parts
from experiments.v8_radiance import layers
from experiments.v8_ray_compare import library, counts
from experiments.v9_render import load, project, formatted, image_score
from experiments.v9_options import stream, render
from experiments.v9_trim import bounded
from experiments.v5_score import geometry, probes
from splatgain import v10_surface as ops
from splatgain.v8_radiance import unpack, encode
from splatgain.v8_support import rewrite
from splatgain.v8_unranged import SIZE
from splatgain.v9_order import field, accumulate, native
from splatgain.v9_trim import observations

B = ("base", "sparse", "projected", "flanks", "fixed", "wrong")
ARMS = dict(A=ops.A, B=B, C=ops.C, D=ops.D)


def selected(source, mask):
    t,k,z,c,group=source
    return t[mask],k,z[mask],c[mask],group[mask]


def split(s):
    assert s in TUM + SYNTH + LAPS
    full=stream(s)
    left,right=ops.split_mask(full[-1])
    assert (left ^ right).all()
    return selected(full,left),selected(full,right)


def denser(s,source):
    # Extra only. Exclude *all* sparse observations, including the withheld fifths.
    from lz4.frame import decompress
    from hashlib import sha256
    from experiments.v4_sources import legacy
    assert s in LAPS
    n=int(s[-1])
    with legacy():
        from experiments.v3j_protocol import lap,keep
    folder=COR/"paths"/str(n)
    with np.load(folder/"track.npz") as f:
        ids=f["ids"]
        assert np.array_equal(ids,keep(n)) and all(lap(j)!=n for j in ids)
        take=ids%32==16
        T=f["poses"][take]
    extra=ids[take]
    assert len(extra)>0 and not np.intersect1d(extra,ids[ids%32==0]).size
    checks={int(r["id"]):r["sha"]for r in read(folder/"list.csv")}
    c,z=[],[]
    for i in extra:
        buf=decompress((folder/"frames"/str(i)).read_bytes())
        assert sha256(buf).hexdigest()==checks[i]
        c.append(np.frombuffer(buf,"u1",921600).reshape(480,640,3))
        z.append(np.frombuffer(buf,"<u2",307200,921600).reshape(480,640))
    t,k,d,rgb,tag=source
    groups=np.array([lap(j)!=lap(ids[ids%32==0][0])for j in extra])
    return (torch.cat((t,gpu(T))),k,torch.cat((d,gpu(np.stack(z).astype("f")*.001))),
            torch.cat((rgb,gpu(np.stack(c),torch.uint8))),torch.cat((tag,gpu(groups,torch.long))))


def sensor(src):
    t,k,z,c,group=src
    return (t.cpu().numpy().astype("d"),c.cpu().numpy(),
            (z.cpu().numpy()*5000.).round().astype("uint16"),k)


def initialize(src):
    from experiments.v8_grid import constructor,binary
    from experiments.v8_native import NATIVE
    from splatgain.v8_condition import condition
    t,c,z,k=sensor(src)
    start,t,_=constructor(t,c,z,k,640,4,binary(640))
    (a,b),_=condition(start,c,z,k,t,NATIVE/"guard.so",threads=3,group=False)
    data=len(a).to_bytes(4,"little")+a+b
    g=np.vstack(parts(data))
    return encode(data,(g[:,11:]*255.).round().astype("u1"),np.zeros((len(g),3,0),"i1"))


def clock(s):
    from experiments.v8_real_grid import frames
    from splatgain.v8_deploy import observations as read_stream
    from splatgain.v7_stream import checked_stream
    # The published timing row, not the best-performing map.
    row,=[v for v in read(Path("results/v9/clock.csv"))
          if v["scene"]==s and v["rep"]=="2" and v["arm"]=="original"]
    folder=ROOT/"v9_clock/2/original"/f"{int(row['position']):04d}"
    path=folder/"field.bin"
    inputs=folder/"tracker/mav0"
    assert digest(path)==row["map_id"] and digest(inputs/"gt_trajectory.csv")==row["camera"]
    prior,=[v for v in read(Path("results/v7/stream_serial.csv")) if v["scene"]==s]
    assert all(row[k]==prior[k] for k in ("camera","writes"))
    assert checked_stream(inputs/"coarse.bin",int(row["writes"]))==prior["sensor"]
    t,c,z=read_stream(inputs)
    T,C,Z,k,_=frames(s,640)
    assert np.array_equal(T,t)
    assert np.array_equal(c,C[:,1::4,1::4]) and np.array_equal(z,Z[:,1::4,1::4])
    buf=path.read_bytes()
    src=(gpu(T),k,gpu(Z.astype("f")*.0002),gpu(C,torch.uint8),gpu(np.arange(len(t))%2,torch.long))
    return buf[:SIZE],buf[SIZE:],src


def changes(raw, values):
    fields,codes=unpack(raw)
    parts0=values.cpu().split([len(g)for g in fields])
    adjusted=[bounded(a,b)[0]for a,b in zip(parts0,fields,strict=True)]
    buf,n=rewrite(raw,adjusted)
    result,after=unpack(buf)
    assert n==0 and all(np.array_equal(x,y)for x,y in zip(after,codes,strict=True))
    assert all(np.array_equal(x[:,11:],y[:,11:])for x,y in zip(result,fields,strict=True))
    return buf


def shift(raw,source):
    t,k,z,c,labels=source
    matrices=torch.linalg.inv(t)
    K=t.new_tensor([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    cloud=tuple(g for g,_ in layers(raw))
    g=torch.cat(cloud)
    ray,fn=library(),native(ROOT/"v9/native/order.so")
    moments=g.new_zeros(len(g),2,5)
    for start in range(0,len(t),3):
        i=slice(start,start+3)
        original,stats=field(cloud,matrices[i],K,*z.shape[1:],ray,fn)
        moments+=accumulate(g,matrices[i],K,z[i],labels[i],original,stats)
    for key,y in ops.signed_maps(g,moments):
        yield key,changes(raw,y)


def move(raw,source):
    t,c,z,k=sensor(source)
    g=np.vstack(unpack(raw)[0])
    votes=observations(ROOT/"v9/native/trim.so",g,t,k,z,source[-1].cpu().numpy(),threads=4)
    x=gpu(g)
    v=gpu(votes)
    for mode in ops.C[1:]:
        yield mode,changes(raw,ops.transfer(x,v,mode))


def write_file(folder,key,buf):
    f=folder/(key+".bin")
    with f.open("xb")as stream:
        stream.write(buf)
    assert f.read_bytes()==buf


def orient(buf,mode):
    from splatgain.v9_partition import pack, partition, decide
    from experiments.v9_partition_maps import selected
    rec=pack(buf)
    scores=rec["initial"]
    if mode=="flanks":
        data=rec["record"]
        scores=scores+1.2*data[...,12]-.65*data[...,19]-.25
    answer=decide(partition(scores,rec["valid"]),rec,
                  variant={"wrong":"wrong","fixed":"zero"}.get(mode,"live"))
    return selected(buf,answer)


def corridor(source,raw,folder,s):
    from splatgain.v10_pairs import packet
    pair=tuple(g for g,_ in layers(raw))
    rows=[]
    for sparse in (True,False):
        src=source if sparse else denser(s,source)
        depths=render(pair,*src[:3],library())
        buf,info=packet(src,depths)
        for key in (("sparse",) if sparse else B[2:]):
            field,stats=orient(buf,key)
            write_file(folder,key,field)
            rows.append(dict(scene=s,arm=key,exposures=len(src[0]),**info,
                             active=stats["active"],adjusted=stats["adjusted"],rotated=stats["rotated"]))
        del buf,depths,src
    write_table(folder/"pairs.csv",rows)


@torch.no_grad()
def build(task,s,folder):
    assert s in CASES[task]
    folder.mkdir(parents=True,exist_ok=False)
    if task in ("A","B"):
        source,other=split(s)
        check=len(other[0])
        del other
        raw=initialize(source)
        prefix=b""
    else:
        prefix,raw,source=clock(s)
        check=0
    write_file(folder,"base",prefix+raw)
    if task=="B":
        corridor(source,raw,folder,s)
    else:
        items=(shift(raw,source) if task=="A" else move(raw,source) if task=="C" else
               ops.refit(layers(raw),source,raw,run_root()/"visible.so"))
        for key,data in items:
            assert len(data)==len(raw)
            if task=="D":
                assert all(np.array_equal(a[:,:11],b[:,:11])for a,b in zip(
                    unpack(data)[0],unpack(raw)[0],strict=True))
            write_file(folder,key,prefix+data)
    assert {f.stem for f in folder.glob("*.bin")}==set(ARMS[task])
    signature=seal(folder,dict(scene=s,task=task,source=len(source[0]),held=check))
    print("sealed",task,s,len(ARMS[task]),flush=True)
    return signature


def held_views(src):
    from experiments.eth_maps import measured
    from splatgain.v3af_shape import triples
    t,c,z,k=sensor(src)
    K=np.array([[k[0],0.,k[2]],[0.,k[1],k[3]],[0.,0.,1.]])
    for T,x,d in zip(t,c,z,strict=True):
        truth=d.astype("d")/5000.
        yield T,x,truth,K,measured(d),{r:triples(truth,r) for r in (3,7)},None


def queries(s):
    if s not in SYNTH:
        yield from probes(s)
    else:
        from experiments.v8_icl_read import targets,slots
        for sample,_,_ in targets(s[0],slots(s[0])[1]):
            yield sample

def run_fields(fields, overlays, ctx, ray, peak, ids):
    z0,pic0=project(fields["base"],ctx,ray,ids)
    yield "base",z0,pic0
    for key in fields:
        if key!="base":
            yield key,*project(fields[key],ctx,ray,ids)
    if overlays:
        from splatgain.v9_peaks import separate,rule
        k,V,_,_,_,_,_,lost=ctx
        for name,g in overlays.items():
            info,_=separate(g,V,k[0],480,640,peak)
            info[lost]=0.
            rgb=g[info[...,7].long().clamp_min(0),11:14]
            z=[]
            enabled=None
            for depth in z0.unbind(-1):
                d,on=rule(info,depth,.70)
                z.append(d)
                if enabled is None:
                    enabled=on
            # Fixed appearance from the expected-depth decision for both depth readouts.
            out=torch.lerp(pic0.float()/255.,rgb,info[...,0,None].clamp(0.,1.))
            pic=torch.where(enabled[...,None],(out*255.).clamp(0.,255.).byte(),pic0)
            yield name,torch.stack(z,-1),pic


@torch.no_grad()
def measure(fields, overlays, it, head, cnn):
    from splatgain.v8_unranged import angular
    from experiments.v9_peaks import LIB,kernel
    from splatgain.v5_wire import decode
    peak=kernel(LIB) if overlays else None
    fields=load(fields)
    overlays={k:gpu(decode(v))for k,v in overlays.items()}
    ray=library()
    geo,cols={},{}
    views=0
    while batch:=list(islice(it,4)):
        ctx=geometry(batch)
        K,V,c,d,valid,_,_,_=ctx
        rgb=c.float().permute(0,3,1,2).contiguous()
        ids=angular(K[0],torch.linalg.inv(V)[:,:3,:3],480,640)
        for key,z,pic in run_fields(fields,overlays,ctx,ray,peak,ids):
            assert torch.isfinite(z).all()
            if key=="base":
                ref=z
            if head["task"]=="D":
                assert torch.equal(z,ref)
            for j,m in enumerate(("expected","band_ray")):
                q=z[...,j]
                before=ref[...,j]
                _,r=counts(torch.stack((before,q),-1),ctx)
                diff=q.double()-d
                old=before.double()-d
                good=valid & (q>0.)
                previous=valid & (before>0.)
                near=good & (diff<-.10)
                was=previous & (old<-.10)
                fine=good & (diff.abs()<=.02)
                former=previous & (old.abs()<=.02)
                r.update(near2=(good & (diff<-.02)).sum(),far2=(good & (diff>.02)).sum(),
                         fixed2=(fine & ~former).sum(),broken2=(former & ~fine).sum(),
                         added_near=(near & ~was).sum(),removed_near=(was & ~near).sum(),
                         near_to_miss=(was & ~good).sum(),near_to_good=(was & good & (diff.abs()<=.10)).sum())
                geo.setdefault((key,m),Counter()).update(r)
            cols.setdefault(key,Counter()).update(image_score(rgb,pic,valid,cnn))
        views+=len(batch)
    return formatted(geo,cols,views,head)


@torch.no_grad()
def grade(task,s,folder,signature,cnn,limit=None):
    metadata=verify(folder,signature)
    assert metadata["task"]==task and metadata["scene"]==s
    items={k:(folder/(k+".bin")).read_bytes()for k in ARMS[task]}
    fields,extra=({"base":items.pop("base")},items) if task=="B" else (items,{})
    results=[]
    for subset in (("held","query") if task in ("A","B") else ("query",)):
        iterator=held_views(split(s)[1]) if subset=="held" else queries(s)
        logs=measure(fields,extra,islice(iterator,limit),dict(task=task,scene=s,subset=subset),cnn)
        if limit is None:
            if subset=="held":
                assert logs[0]["views"]==metadata["held"]
            if task in ("C","D"):
                r,=[v for v in read(Path("results/v9/clock_score.csv"))
                    if v["scene"]==s and v["arm"]=="original_2"]
                assert all(logs[0][k]==int(r[k])for k in ("valid","ok10","ok2","miss","close","r3_hit","r7_hit","sse"))
        results.extend(logs)
        print("read",task,s,subset,logs[0]["views"],len(logs),flush=True)
    return results


def stage(task, root, smoke=False):
    from experiments.v3o_controls import metric
    init()
    path=root/task
    path.mkdir(exist_ok=False)
    cases=CASES[task][:1] if smoke else CASES[task]
    commitments={}
    for s in cases:
        commitments[s]=build(task,s,path/s)
        torch.cuda.empty_cache()
    from experiments.v10_protocol import record
    record(path/"maps.json",commitments)
    cnn=metric()
    results=[]
    for s in cases:
        data=grade(task,s,path/s,commitments[s],cnn,2 if smoke and task in ("A","B") else None)
        write_table(path/(s+".csv"),data)
        results+=data
    write_table(path/"quality.csv",results)
    if task=="B":
        write_table(path/"pairs.csv",[r for s in cases for r in read(path/s/"pairs.csv")])
    print("done",task,len(results),torch.cuda.max_memory_allocated()/2**20,flush=True)
