"""Extra ridge sites and individual measurements in six other cameras, write-only."""
import os
import sys
import json
from pathlib import Path
import numpy as np
import torch
from experiments import v5_packets as original
from experiments.v5_witness import observe
from experiments.v5_data import DEV,CASES,PRIVATE,BANK
from experiments.v4_queue import ROOT,sha,atomic,run
from experiments.v4_sources import preload
from experiments.v4_controls import save

DEST=ROOT/"evidence"
EXTRA=64


def ridge(z,chosen):
    """Select an additional disjoint location per 8 x 8 partition when possible."""
    n,h,w=z.shape
    y,x=torch.meshgrid(torch.arange(h,device=z.device),torch.arange(w,device=z.device),indexing="ij")
    center=(z>0)&(x>=7)&(x<w-7)&(y>=7)&(y<h-7)
    center.flatten(1).scatter_(1,chosen,False)
    peak=torch.zeros_like(z)
    where=torch.zeros_like(z,dtype=torch.long)
    for r in (3,7):
        for step in (r,w*r,(w+1)*r,(w-1)*r):
            a=z.flatten(1).roll(step,1).reshape_as(z)
            b=z.flatten(1).roll(-step,1).reshape_as(z)
            gap=torch.minimum(a,b)-z
            valid=center&(gap>.100001)
            score=valid*((3. if r==3 else 2.)+gap.clamp(0,.4))
            where=torch.where(score>peak,step,where)
            peak=torch.maximum(peak,score)
    bin_id=(y*8//h*8+x*8//w).flatten()[None].expand(n,-1)
    value=z.new_zeros(n,EXTRA).scatter_reduce_(1,bin_id,peak.flatten(1),"amax")
    idx=torch.arange(h*w,device=z.device)[None].expand_as(bin_id)
    best=bin_id.new_full((n,EXTRA),h*w).scatter_reduce_(1,bin_id,
         torch.where(peak.flatten(1)==value.gather(1,bin_id),idx,h*w),"amin")
    best=best.clamp(0,h*w-1)
    offset=where.flatten(1).gather(1,best)
    return torch.stack([best,best-offset,best+offset],-1),value


def observations(b,c,z,K,T):
    n,h,w=z.shape
    R=torch.tensor(T[:,:3,:3],device=z.device,dtype=z.dtype)
    O=b["origin"]
    distance=torch.cdist(O,O)+1.5*(1.-R[:,:,2]@R[:,:,2].T)
    distance.fill_diagonal_(torch.inf)
    near=distance.argsort(dim=1,stable=True)[:,:6]
    src=torch.arange(n,device=z.device)
    assert not (near==src[:,None]).any()
    p=b["xyz"]
    P=torch.einsum("ntbvi,nvij->ntbvj",p[...,None,:]-O[near][:,None,None],R[near])
    depth=P[...,2]
    uv=P[...,:2]/depth[...,None].clamp_min(.10)*z.new_tensor(K[:2])+z.new_tensor(K[2:])
    x,y=uv.round().long().unbind(-1)
    good=(x>=1)&(x<w-1)&(y>=1)&(y<h-1)&(depth>.1)&b["active"][...,None]
    pix=(y*w+x).clamp(w+1,h*w-w-2)
    views=near[:,None,None]
    # Keep the original centre residual and distinguish competing surface samples.
    depth4=torch.stack([z.flatten(1)[views,pix+shift]for shift in (0,1,-1,w,-w)],-1)
    color=c.flatten(1,2)[views,pix].float()/255
    color_error=color-b["rgb"][...,None,:]
    visible=good&(depth4[...,0]>0)
    scale=(.015+.003*depth.square()).clamp_max(.07)
    signed=(depth4-depth[...,None])/scale[...,None]
    valid=depth4>0
    e=signed[...,0]
    xaxis=(O[near]-O[:,None])[:,None,None].expand(*e.shape,3)
    local=torch.cat([signed.clamp(-5,5)/5,valid.float(),color_error,
                  uv-uv.round(),xaxis.clamp(-1,1),scale[...,None]*10,
                  visible.float()[...,None]],-1)
    assert local.shape[-1]==20
    local=local*good[...,None]
    aligned=(e.abs()<=1.)&visible
    reliable=(aligned.sum(-1)>=2)&b["active"]
    separated=(b["score"]>=2)&b["active"][:,:,1]
    return dict(witness_features=local,visible=visible,reliable=reliable,
                ridge=separated,through=visible&(depth4[...,0]>depth+.1),
                hidden=visible&(depth4[...,0]<depth-.1))


def prepare(c,z,k,T,g):
    depth,rgb,p,score=original.observe_input(c,z)
    additions=[ridge(depth[i:i+8],p[i:i+8,:,0]) for i in range(0,len(p),8)]
    add,value=(torch.cat(v)for v in zip(*additions))
    merged=(depth,rgb,torch.cat([p,add],1),torch.cat([score,value],1))
    b=original.build(c,z,k,T,g,resident=True,prepared=merged)
    b.update(observations(b,rgb,depth,k,T))
    b["witness"]=observe(b,c,z,k,T,resident=True)
    return b


def produce(s):
    b=prepare(*original.inputs(BANK/s))
    d=DEST/s
    d.mkdir(parents=True,exist_ok=True)
    data={k:v.contiguous().cpu()for k,v in b.items()}
    assert all(torch.isfinite(v).all() for v in data.values())
    assert data["features"].shape[1:]==(256,62)
    torch.save(data,d/"packet.part")
    (d/"packet.part").replace(d/"packet.pt")
    record=dict(source=sha(BANK/s/"seal.json"),data=sha(d/"packet.pt"),frames=len(data["features"]),
          extra=int(data["active"][:,192:,1].sum()),enabled=int(data["eligible"].sum()),
          supported=int(data["reliable"][:,:,1].sum()),narrow=int(data["ridge"].sum()))
    atomic(d/"seal.json",record)
    print(s,record["extra"],record["supported"])


def packet(s,train=False):
    d=DEST/s
    q=json.loads((d/"seal.json").read_text())
    p=BANK/s/"seal.json"
    assert q["source"]==sha(p) and q["data"]==sha(d/"packet.pt")
    b=torch.load(d/"packet.pt",map_location="cuda",weights_only=True)
    if train:
        assert s in CASES
        f=BANK/s/"target.npz"
        assert sha(f)==json.loads(p.read_text())["files"][f.name]
        with np.load(f)as z:
            b["target"]=tuple(torch.as_tensor(z[k].astype(typ),device="cuda")for k,typ in
                              (("rgb","u1"),("z","i4"),("T","f")))
    return b


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        torch.cuda.set_per_process_memory_fraction(.15)
        preload()
        for s in sys.argv[1:]:
            produce(s)
    else:
        groups=[list(CASES+DEV)[i::5]for i in range(5)]
        run("evidence",{str(i):(set(),"v6_data",q,[f"evidence/{s}/seal.json"for s in q])for i,q in enumerate(groups)},5)
        save("inputs",[dict(name=s,**json.loads((DEST/s/"seal.json").read_text())) for s in (*CASES,*DEV) if s not in PRIVATE])
