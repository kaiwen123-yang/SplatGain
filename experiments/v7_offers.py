"""Collect the optical side effects of specific edits. Novel views only supply training labels."""
import json
import os
import sys
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.v7_map import ROOT,source,run,sha,atomic,setup,emit,read
from experiments.v7_neighbors import load as packet,path,PLAN
from experiments.v7_data import CASES,PRIVATE,PUBLIC,target
from experiments.v7_equal import bank
from experiments.v5_summary import verify_group
from splatgain.v7_marginal import accumulate

DEST=ROOT/"offers"
VIEWS=4


def pose(b):
    O=b["origin"].cpu().numpy()
    Q=b["rot"].cpu().numpy()
    T=np.repeat(np.eye(4)[None],len(O),0)
    T[:,:3,:3]=Rotation.from_quat(Q[:,[1,2,3,0]]).as_matrix()
    T[:,:3,3]=O
    return T


def scatter(b,ob,old,birth,match):
    n=len(b["g"])
    out=ob.new_zeros(*birth.shape,2,ob.size(-1))
    out[:,:,0]=ob[:n][b["id"]]
    out[:,:,0]*=match[...,None]
    out[:,:,1][birth]=ob[n:]
    return out


def compute(b,c,z,k,T,old,birth,match,owner,f,op):
    n=len(b["g"])
    parts=[]
    edges=np.linspace(0,len(T),VIEWS+1,dtype=int)
    for i,j in zip(edges[:-1],edges[1:]):
        p=slice(i,j)
        v=accumulate(f,op,owner-int(i),n,c[p],z[p],k,T[p],batch=6)
        parts.append(scatter(b,v,old,birth,match))
    values=torch.stack(parts,3)
    legal=(values[...,16].sum(3)>.025)
    legal[:,:,0]&=old[b["id"]]&match
    legal[:,:,1]&=birth
    assert torch.isfinite(values).all()
    return values,legal


@torch.inference_mode()
def prepare(s,m,variant):
    d=DEST/m/variant/s
    d.mkdir(exist_ok=True,parents=True)
    b,_=packet(s,m,variant)
    c,z,k,T,_=source(s,m)
    if s in PUBLIC and variant!="real":
        ids=np.unique(np.rint(np.linspace(0,len(T)-1,min(len(T),12))).astype(int))
        c,z,T=c[ids],z[ids],T[ids]
    cameras=pose(b)
    assert len(T)==len(cameras)
    if variant=="real":
        assert np.allclose(cameras,T,atol=2.e-5)
    old,birth,match,owner,f,op=bank(b)
    n=len(b["g"])
    values,legal=compute(b,c,z,k,cameras,old,birth,match,owner,f,op)
    # No evaluator data can enter this file.
    file=d/"write.pt"
    half=values.half()
    assert torch.isfinite(half).all()
    torch.save((half.cpu(),legal.cpu()),file)
    ids=b["id"][legal[...,0]]
    counts=[int(len(ids.unique())),int(legal[...,1].sum())]
    teach="none"
    if s in CASES:
        color,dep,P=target(s)
        assert len(P)==6 and len(T)==12 and m=="direct"
        empty_owner=torch.full_like(owner,-1)
        # Labels see the instructor's six held-out cameras, including for births.
        trial=accumulate(f,op,empty_owner,n,color,dep,k,P,
                         prepared=(dep.float()/5000.,color),batch=6)
        goal=scatter(b,trial,old,birth,match)
        assert torch.isfinite(goal).all()
        aux=d/"teach.pt"
        torch.save(goal.cpu(),aux)
        teach=sha(aux)
    record=dict(scene=s,mode=m,variant=variant,writes=len(T),old=counts[0],new=counts[1],
              bank=sha(path(s,m,variant)/"seal.json"),observed=sha(file),target=teach)
    atomic(d/"seal.json",record)
    print(s,m,variant,*counts)


def load(s,m="direct",mode="real",training=False):
    b,q=packet(s,m,mode,training)
    d=DEST/m/mode/s
    rec=json.loads((d/"seal.json").read_text())
    assert rec["bank"]==sha(path(s,m,mode)/"seal.json")and sha(d/"write.pt")==rec["observed"]
    values,eligible=torch.load(d/"write.pt",map_location="cuda",weights_only=True)
    b.update(offer=values.float(),eligible=eligible)
    if training:
        assert s in CASES and m=="direct" and sha(d/"teach.pt")==rec["target"]
        b["teach"]=torch.load(d/"teach.pt",map_location="cuda",weights_only=True)
    return b,q


def queue():
    verify_group(ROOT,"neighbors",6)
    jobs={str(i):(set(),"v7_offers",[str(i)],[f"offers/{m}/{v}/{s}/seal.json"for s,m,v in PLAN[i::6]])for i in range(6)}
    run("offers",jobs,6)
    meta=[json.loads((DEST/m/v/s/"seal.json").read_text())for s,m,v in PLAN if s not in PRIVATE]
    emit.save("offers",meta)


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        setup()
        torch.cuda.set_per_process_memory_fraction(.14)
        for args in PLAN[int(sys.argv[1])::6]:
            prepare(*args)
