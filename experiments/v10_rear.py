"""Open a path to the old surface by changing the opacity of the newer physical layer."""
import os
import sys
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from collections import Counter

import torch
import numpy as np

from experiments.v10_protocol import DEV,LAPS,run_root,record,seal,verify,check_code,digest,write_table
from experiments.v10_queue import checked
from experiments.v10_guard import SHARDS,base
from experiments.v10_maps import split,denser,queries,library,geometry,layers,init,write_file,read,unpack,rewrite
from experiments.v8_radiance import projected
from experiments.v9_peaks import kernel,LIB,separate
from experiments.v9_render import image_score,formatted,project,load
from experiments.v8_ray_compare import counts
from splatgain.v8_unranged import angular

ARMS=("base","agreed","pooled","soft","scrambled","unconditional","strong")


def votes(old,new,depth):
    if old.shape!=new.shape or old.shape!=depth.shape:
        raise ValueError("shape mismatch")
    valid=(depth>=.3)&(depth<=8.)&(new>0.)
    rear=(old>0.)&(old-new>.1)
    good_old=(old-depth).abs()<=.1
    good_new=(new-depth).abs()<=.1
    fix=valid & rear & good_old & (new-depth<-.1)
    harm=valid & good_new & ((~good_old)|(old<=0.))
    protect=valid & ((new-depth).abs()<=.02) & ((old-depth).abs()>.02)
    return fix, harm, protect


def decide(counts,active):
    fixed,damage,fine=counts.unbind(-1)
    price=2.*damage+.25*fine
    dual=((fixed>price)&(fixed>=1)).all(1)&active
    loose=(fixed.sum(1)>price.sum(1))&(fixed.sum(1)>=2)&active
    stricter=dual & (damage.sum(1)==0)
    shifted=torch.zeros_like(active)
    shifted[active]=dual[active].roll(int(active.sum())//2)
    assert int(shifted.sum())==int(dual.sum())
    return dict(agreed=dual,pooled=loose,soft=dual,scrambled=shifted,
                unconditional=active,strong=stricter)


@torch.no_grad()
def build(root,s,folder):
    folder.mkdir()
    src,_=split(s)
    if s in LAPS:
        src=denser(s,src)
    t,k,z,c,labels=src
    K=t.new_tensor([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    raw=base(root,s)
    pair=layers(raw)
    before=unpack(raw)[0]
    g=pair[1][0]
    fn=kernel(LIB)
    sums=torch.zeros((len(g)+1,2,3),device=g.device,dtype=torch.long)
    for j in range(0,len(t),4):
        sl=slice(j,j+4)
        view=torch.linalg.inv(t[sl])
        lost=torch.zeros(len(view),device=t.device,dtype=torch.bool)
        a,b=projected(pair,view,K,480,640,lost)
        peaks,_=separate(g,view,K,480,640,fn)
        idx=peaks[...,7].long()
        assert not ((idx<0)&(b[0]>0.)).any()
        source=(idx+1)*2+labels[sl,None,None]
        contribution=torch.stack(votes(a[0],b[0],z[sl].double()),-1)
        sums.view(-1,3).index_add_(0,source.flatten(),contribution.view(-1,3).long())
    ledger=[]
    for key,take in decide(sums[1:],g[:,10]>0.).items():
        mod=before[1].copy()
        mask=take.cpu().numpy()
        mod[mask,10]*=.5 if key=="soft" else 0.
        buf,clipped=rewrite(raw,(before[0],mod))
        assert not clipped and len(buf)==len(raw)
        after=unpack(buf)[0]
        assert np.array_equal(after[0],before[0])
        assert np.array_equal(after[1][:,:10],before[1][:,:10])
        assert np.array_equal(after[1][:,11:],before[1][:,11:])
        write_file(folder,key,buf)
        ledger.append(dict(scene=s,arm=key,active=int((g[:,10]>0.).sum()),selected=int(take.sum()),
                           changed=int((after[1][:,10]!=before[1][:,10]).sum())))
    write_table(folder/"edits.csv",ledger)
    seal(folder,dict(scene=s))
    print("sealed",s,ledger[0]["selected"],flush=True)


@torch.no_grad()
def grade(root,s,folder,cnn,limit=None):
    assert verify(folder)["scene"]==s
    arms=load({a:(base(root,s) if a=="base"else(folder/(a+".bin")).read_bytes())for a in ARMS})
    ray=library()
    it=islice(queries(s),limit)
    geo,cols={},{}
    views=0
    while batch:=list(islice(it,4)):
        ctx=geometry(batch)
        K,V,c,target,valid,_,_,_=ctx
        rgb=c.float().permute(0,3,1,2).contiguous()
        ids=angular(K[0],torch.linalg.inv(V)[:,:3,:3],480,640)
        for key,item in arms.items():
            z,pic=project(item,ctx,ray,ids)
            if key=="base":
                ref=z
            for j,mode in enumerate(("expected","band_ray")):
                after=z[...,j]
                before=ref[...,j]
                _,q=counts(torch.stack((before,after),-1),ctx)
                diff=after.double()-target
                start=before.double()-target
                prev=valid&(before>0)
                hit=valid&(after>0)
                near=prev&(start<-.10)
                now=hit&(diff<-.10)
                good=hit&(diff.abs()<=.10)
                q.update(near_to_good=(near&good).sum(),near_to_miss=(near&~hit).sum(),
                         locked_to_good=(prev&(start<-.20001)&good).sum(),
                         added_near=(now&~near).sum(),removed_near=(near&~now).sum(),
                         near2=(hit&(diff<-.02)).sum(),far2=(hit&(diff>.02)).sum(),
                         fixed2=(hit&(diff.abs()<=.02)&~(prev&(start.abs()<=.02))).sum(),
                         broken2=(prev&(start.abs()<=.02)&~(hit&(diff.abs()<=.02))).sum())
                geo.setdefault((key,mode),Counter()).update(q)
            cols.setdefault(key,Counter()).update(image_score(rgb,pic,valid,cnn))
        views+=len(batch)
    data=formatted(geo,cols,views,dict(scene=s,task="Rear",subset="query"))
    if limit is None:
        for row in data[:2]:
            ref,=[r for r in read(root/"Read"/(s+".csv"))if r["subset"]=="query" and
                  r["arm"]=="base" and row["reader"]==r["reader"]]
            assert all(int(ref[k])==row[k] for k in ("valid","views","close","ok10","ok2","r3_hit","r7_hit","sse"))
    print("read",s,views,flush=True)
    return data


def main(root):
    dest=root/"Rear"
    dest.mkdir()
    for name in ("A","B","Read","Reach"):
        checked(root,name)
    for mode in ("build","read"):
        def one(i):
            with (dest/f"{mode}{i}.log").open("xb")as f:
                subprocess.run([sys.executable,"-B","-m","experiments.v10_rear",mode,str(i)],
                               stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(one,range(4)))
        if mode=="build":
            for s in DEV:
                assert verify(dest/s)["scene"]==s
            record(dest/"maps.json",{s:digest(dest/s/"seal.json")for s in DEV})
    write_table(dest/"edits.csv",[r for s in DEV for r in read(dest/s/"edits.csv")])
    write_table(dest/"quality.csv",[r for s in DEV for r in read(dest/(s+".csv"))])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    os.umask(0o077)
    root=run_root()
    check_code(root)
    if len(sys.argv)==3:
        init()
        mode=sys.argv[1]
        if mode=="read":
            from experiments.v3o_controls import metric
            cnn=metric()
        for s in SHARDS[int(sys.argv[2])]:
            folder=root/"Rear"/s
            if mode=="build":
                build(root,s,folder)
            else:
                write_table(root/"Rear"/(s+".csv"),grade(root,s,folder,cnn))
    else:
        stamp=root/"status/Rear.json"
        assert not stamp.exists() and not (root/"Rear").exists()
        rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        meta=dict(stage="Rear",commit=rev,exit=1,revision=digest(root/"revision.json"),start_ns=time.time_ns())
        try:
            main(root)
            check_code(root)
            meta.update(seal=seal(root/"Rear",dict(stage="Rear",commit=rev)),exit=0)
        finally:
            meta["end_ns"]=time.time_ns()
            record(stamp,meta)
