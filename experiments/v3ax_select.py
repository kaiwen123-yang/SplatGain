"""Use only the competing delivery's byte count. No competing colours, depths, poses or query data."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import os
import sys
import time

import cv2
import numpy as np
import sg_ray_selection as solver

from experiments import v3ag_transfer as transfer, v3av_equal as recovered
from experiments.v3ag_transfer import LOCK, read, publish, digest
from splatgain.v3ax_budget import projected,capacity,select_bytes
from splatgain.v3au_rays import probes
from splatgain.v3x_compact import unpack

RUN=Path(os.environ["SG_RUN"])
ROOT=RUN/"byte_limit"
OUT=RUN/"results/v3ax"
SOURCES=("known","sensor","anchored","learned")
ARMS=("even","peak","single","cover","aware","wide_even","wide_single","wide_cover","wide_aware")
REFIT=("even","aware","wide_even","wide_aware")


def recipe(key):
    assert key in SOURCES
    if key in ("known","sensor"):
        return RUN/"results/v3ag/transfer",transfer.LOCAL,key,"shared_color"
    return recovered.PUB,recovered.RUN,"sensor","au4" if key=="learned" else "shared_color"


def header(key,s):
    archive,root,mode,parent=recipe(key)
    group=[r for r in read(archive/"models.csv") if r["mode"]==mode and r["scene"]==s]
    h,=[r for r in group if r["arm"]==parent]
    peer,=[r for r in group if r["arm"]=="go"]
    assert h["sensor"]==peer["sensor"] and h["track"]==peer["track"]
    return h,root/mode/"maps"/s/parent,int(peer["bytes"])


@contextmanager
def data(key):
    with (transfer.cohort() if key in ("known","sensor") else recovered.data()):
        yield


def inputs(key,s):
    _,_,mode,parent=recipe(key)
    h,d,cap=header(key,s)
    p=d/"field.sg16"
    assert digest(p)==h["model"]
    with data(key):
        video=transfer.video_for(s)
        try:
            raw,ids,meta=transfer.eth_data.source(video,mode)
            z,rgb,T,K=raw
            assert meta["sensor"]==h["sensor"] and meta["track"]==h["track"]
            assert all(i%8==0 for i in ids) and len(T)==int(h["writes"])
        finally:
            video.close()
    if key=="learned":
        path=d/"return/poses.f32"
        assert digest(path)==h["pose"]
        T=np.fromfile(path,"<f4").reshape(-1,4,4)
    return h,p,cap,z,rgb,T,K


def ranked(prefix,n,k):
    if prefix=="even":
        return np.floor((np.arange(k)+.5)*n/k).astype(int)
    raise ValueError("unknown sampling rule")


def save(path,blob):
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        tmp=path.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(path)
    assert path.read_bytes()==blob


def build(key,s,workers=2):
    directory=ROOT/key/s
    if (directory/"chosen.csv").exists():
        verify(key,s)
        return
    h,p,limit,z,rgb,T,K=inputs(key,s)
    original=p.read_bytes()
    g=unpack(original)
    live=np.flatnonzero(g[:,10]>0.)
    total=len(live)
    keep=min(total,capacity(limit))
    assert keep>0 and total<=len(g)
    depth=z.astype("f")/5000.
    grid,importance=probes(depth.astype("d"))
    weight=np.zeros_like(depth,dtype="d")
    weight.reshape(len(depth),-1)[grid>=0]=importance
    scale=min(2.,np.sqrt(total/keep))
    metadata=dict(condition=key,scene=s,writes=len(T),sensor=h["sensor"],track=h["track"],
                  parent=h["model"],initial=len(g),live=total,limit_bytes=limit,
                  K=keep,constrained=int(keep<total),samples=len(importance),solver=digest(Path(solver.__file__)))
    records=[]
    expanded={}
    seen={}
    for name in ARMS:
        extended=name.startswith("wide_")
        size=scale if extended else 1.
        select=name.removeprefix("wide_")
        info=dict(marginal_min="",negative="",objective="",heap_rechecks="",hits="",penalty="")
        elapsed=0.
        if keep==total:
            selected=live
        elif select=="even":
            selected=live[ranked("even",total,keep)]
        elif select=="peak":
            selected=live[np.argsort(-g[live,10],kind="stable")[:keep]]
        else:
            if extended not in expanded:
                altered=unpack(select_bytes(original,live,scale=size))
                start=time.monotonic()
                result=projected(solver,altered,T,K,depth,weight,keep,workers=workers)
                elapsed=time.monotonic()-start
                expanded[extended]=result
                print(key,s,"expanded",extended,"K",keep,"incidences",result[3],round(elapsed,3),flush=True)
            values=expanded[extended]
            ids,value,minval,popped,forced=values[("single","cover","aware").index(select)]
            info=dict(marginal_min=minval,negative=forced,objective=value,heap_rechecks=popped,
                      hits=values[3],penalty=values[4])
            selected=live[ids]
        assert len(selected)==len(np.unique(selected))==keep
        data_=select_bytes(original,selected,scale=size)
        assert len(data_)==keep*16+72 and len(data_)<=limit
        dest=directory/name/"field.sg16"
        check=sha256(data_).hexdigest()
        if check==h["model"]:
            seen[check]=p
        if check in seen:
            dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists():
                dest.symlink_to(seen[check])
            assert dest.samefile(seen[check])
        else:
            save(dest,data_)
            seen[check]=dest
        assert digest(dest)==check
        records.append(dict(**metadata,arm=name,scale=size,bytes=len(data_),map_id=check,
                       subset=sha256(np.sort(selected).astype("<i8").tobytes()).hexdigest(),**info,
                       shared_pass_s=elapsed))
    publish(directory,"chosen",records)
    print("sealed",key,s,len(records),total,keep,len(seen),flush=True)


def verify(key,s):
    directory=ROOT/key/s
    rows=read(directory/"chosen.csv")
    h,_,limit=header(key,s)
    assert tuple(q["arm"] for q in rows)==ARMS
    assert all(len({q[k] for q in rows})==1 for k in ("parent","sensor","K","bytes","track"))
    for q in rows:
        path=directory/q["arm"]/"field.sg16"
        assert digest(path)==q["map_id"] and path.stat().st_size==int(q["bytes"])<=limit
        assert h["model"]==q["parent"] and h["sensor"]==q["sensor"]
        assert len(unpack(path.read_bytes()))==int(q["K"])==min(int(q["live"]),capacity(limit))
    return rows


def panel():
    rows=[]
    for key in SOURCES:
        for s in LOCK:
            rows.extend(verify(key,s))
    assert len(rows)==216
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"chosen",rows)
    print("verified",len(rows),"paths",len({r["map_id"] for r in rows}),"fields",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="panel":
        panel()
    else:
        key,s=sys.argv[1:]
        assert key in SOURCES and s in LOCK
        build(key,s)
