"""Match KLT bearings to the same delivered image times. Poses close before truth is loaded."""
from pathlib import Path
from unittest.mock import patch
import time
import sys
import numpy as np
from experiments.v3bb_flow import ROOT,OUT,END,cutoff,read,publish,digest,recover
from experiments import v3ay_pairs as earlier
from splatgain.v3bb_bearings import Tracks,iterate
import sg_bearings

METHODS=("bearing","paired","fixed","unadjusted","motion","features","only_pairs","weak","firm")
FOLDER=ROOT/"solutions"


def build_graph(k):
    info,=read(OUT/"flow.csv")
    path=ROOT/"tracks.npz"
    assert digest(path)==info["archive"]
    ids,T,basal=earlier.links(k)
    with np.load(path,allow_pickle=False) as group:
        n=len(ids)
        assert np.array_equal(group["ids"][:n],ids) and np.array_equal(group["poses"][:n],T)
        assert ids[-1]<=cutoff(k)
        pairs=group["pairs"]
        assert np.all(np.diff(pairs[:,1])>=0)
        m=int(np.sum(pairs[:,1]<n))
        ij=pairs[:m]
        offsets=group["starts"][:m+1]
        values=group["data"][:offsets[-1]]
        f=np.sqrt(np.prod(group["K"].diagonal()[:2]))
    def trans(z,sigma):
        valid=z[:,:,2]>0.
        depth=z[:,:,2].sum(1)/valid.sum(1)
        return np.hypot(.00045,sigma*depth/f)
    flow=Tracks(ij,offsets,values,trans(values,.65),np.ones(m))
    points=np.stack([basal.a,basal.b],axis=1)
    points[:,:,:2]/=points[:,:,2:]
    sift=Tracks(basal.ij,basal.offsets,points,trans(points,1.1),basal.importance)
    both=flow.subset((values[:,:,2]>0).all(1))
    return ids,T,flow,both,sift


def scheme(name,flow,both,sift):
    options={}
    graph=Tracks.concat(flow,sift)
    if name=="motion":
        graph=flow
    elif name=="features":
        graph=sift
    elif name in ("paired","fixed"):
        graph=Tracks.concat(both,sift)
        if name=="fixed":
            options["depth"]=0.
    elif name=="unadjusted":
        options["profile"]=False
    elif name=="only_pairs":
        options["point"]=False
    elif name=="firm":
        options["prior"]=1.
    elif name=="weak":
        options["prior"]=.01
    elif name!="bearing":
        raise ValueError("unknown control")
    return graph,options


def build(k):
    folder=FOLDER/str(k)
    folder.mkdir(exist_ok=True,parents=True)
    ids,T,flow,both,sift=build_graph(k)
    keep=ids%8==0
    assert not np.any(ids%8==4)
    records=[]
    logs=[]
    for name in METHODS:
        graph,params=scheme(name,flow,both,sift)
        start=time.monotonic()
        updated,history=iterate(sg_bearings,T,graph,**params)
        path=folder/(name+".npz")
        with path.with_suffix(".part").open("wb") as f:
            np.savez(f,ids=ids[keep],poses=updated[keep])
        path.with_suffix(".part").replace(path)
        rec=dict(cut=k,arm=name,states=len(T),writes=int(keep.sum()),pairs=len(graph.edges),
                 single=int(np.sum((graph.data[:,:,2]>0).sum(1)==1)),matches=len(graph.data),
                 steps=sum(q["step"]>0. for q in history),seconds=time.monotonic()-start,
                 kernel=digest(Path(sg_bearings.__file__)),source=digest(path))
        records.append(rec)
        logs.extend([dict(cut=k,arm=name,**r) for r in history])
        print(k,name,rec["matches"],rec["steps"],round(rec["seconds"],2),flush=True)
    publish(folder,"steps",logs)
    publish(folder,"frozen",records)


def poses(k,name):
    with np.load(FOLDER/str(k)/(name+".npz"),allow_pickle=False) as f:
        return dict(zip(f["ids"].tolist(),f["poses"],strict=True))


def seal():
    records=[]
    history=[]
    ids,t=recover()
    for k in END:
        d=FOLDER/str(k)
        rows=read(d/"frozen.csv")
        assert tuple(q["arm"] for q in rows)==METHODS
        valid=(ids<=cutoff(k))&(ids%8==0)
        for r in rows:
            a=r["arm"]
            assert r["source"]==digest(d/(a+".npz")) and r["kernel"]==digest(Path(sg_bearings.__file__))
            P=poses(k,a)
            assert list(P)==ids[valid].tolist() and np.array_equal(P[0],t[0])
            assert int(r["states"])==sum(ids<=cutoff(k))
        h=read(d/"steps.csv")
        assert len(h)==9*len(METHODS) and all(float(q["before"])>=float(q["after"]) for q in h)
        records.extend(rows)
        history.extend(h)
    publish(OUT,"graphs",records)
    publish(OUT,"steps",history)
    print("sealed poses",len(records),"iterations",len(history),flush=True)


def score():
    with patch.multiple(earlier,OUT=OUT,seal=seal,FITS=METHODS,poses=poses):
        earlier.audit()


if __name__=="__main__":
    assert __debug__
    key=sys.argv[1]
    if key=="score":
        score()
    else:
        x=key if key=="full" else int(key)
        assert x in END
        build(x)
