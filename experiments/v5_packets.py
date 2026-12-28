"""Physical proposals, visibility and fixed off-axis depth constraints. No queries."""
import sys
import struct
import os
import json
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from experiments.v5_data import BANK,CASES,DEV,ROOT,save_np,atomic,run,sha
from splatgain.v3x_compact import unpack

DEST=ROOT/"packets"
N=192
VIEWS=6


def inputs(path):
    seal=json.loads((path/"seal.json").read_text())
    for f in ("poses.npz","seed.sg16","mapper.json"):
        assert sha(path/f)==seal["files"][f]
    with np.load(path/"poses.npz")as a:
        T=a["T"]
    n=len(T)
    if "write.npz" in seal["files"]:
        assert sha(path/"write.npz")==seal["files"]["write.npz"]
        with np.load(path/"write.npz") as a:
            c,z=a["rgb"],a["z"]
        k=[525,525,319.5,239.5]
    else:
        p=path/"fine.bin"
        assert sha(p)==seal["files"]["fine.bin"]
        with p.open("rb")as f:
            w,h,*k=struct.unpack("<II4f",f.read(24))
        data=np.memmap(p,offset=24,mode="r",dtype=[("c","u1",(h,w,3)),("z","<u2",(h,w))])
        c,z=data["c"],data["z"]
    assert len(c)==len(z)==n==seal["count"]
    g=unpack((path/"seed.sg16").read_bytes())
    return c,z,k,T,g


def picks(z,c):
    h,w=z.shape[-2:]
    center=z>0
    best=torch.zeros_like(z)
    step=torch.full_like(z,3,dtype=torch.long)
    # Keep both isolated ridges and single discontinuities. Textured surfaces
    # compete for remaining positions. A tile may be absent.
    for u in (3,3*w,3*w+3,3*w-3,7,7*w,7*w+7,7*w-7):
        a,b=[torch.roll(z.flatten(1),t,1).view_as(z) for t in (-u,u)]
        jumps=((a>z+.10).float()+(b>z+.10).float())
        contrast=(a-b).abs().clamp(max=.20)*2
        cost=(jumps+contrast)*((a>0)&(b>0)).float()
        better=cost>best
        step=torch.where(better,u,step)
        best=torch.maximum(best,cost)
    y,x=torch.meshgrid(torch.arange(h,device=z.device),torch.arange(w,device=z.device),indexing="ij")
    for axis,offset in ((1,3*w),(2,3)):
        v=(c-torch.roll(c,2,axis)).abs().mean(-1)
        step=torch.where(v>best,offset,step)
        best=torch.maximum(best,v)
    ok=center&(x>=7)&(y>=7)&(x+7<w)&(y+7<h)
    # Disjoint bins even for nonintegral ETH3D aspect ratios.
    cell=((y*12//h)*16+x*16//w).flatten()[None].expand(len(z),-1)
    score=(best*ok.float()).flatten(1)
    peak=z.new_zeros(len(z),N).scatter_reduce_(1,cell,score,"amax")
    ix=torch.arange(h*w,device=z.device)[None].expand_as(score)
    ids=cell.new_full((len(z),N),h*w).scatter_reduce_(1,cell,
            torch.where(score==peak.gather(1,cell),ix,h*w),"amin")
    ids=ids.clamp(7*w+7,h*w-7*w-8)
    offset=step.flatten(1).gather(1,ids)
    p=torch.stack([ids,ids-offset,ids+offset],-1).clamp(0,h*w-1)
    return p,offset,peak


def observe_input(c,z):
    n,h,w=z.shape
    depth=torch.empty((n,h,w),device="cuda")
    rgb=torch.empty((n,h,w,3),device="cuda",dtype=torch.uint8)
    records=[]
    for i in range(0,n,8):
        sl=slice(i,i+8)
        v=torch.as_tensor(z[sl].astype(np.int32),device="cuda").float()/5000.
        depth[sl]=torch.where((v>=.3)&(v<=8),v,0.)
        rgb[sl].copy_(torch.from_numpy(c[sl].copy()))
        records.append(picks(depth[sl],rgb[sl].float()/255))
    p,_,score=[torch.cat(a)for a in zip(*records)]
    return depth,rgb,p,score


def build(c,z,k,T,g,*,resident=False,prepared=None):
    n,h,w=z.shape
    f=torch.tensor(k[:2],device="cuda")
    principal=torch.tensor(k[2:],device="cuda")
    t=torch.tensor(T,device="cuda",dtype=torch.float)
    z,rgb,p,score=observe_input(c,z) if prepared is None else prepared
    view=torch.arange(n,device=z.device)[:,None,None]
    d=z.flatten(1)[view,p]
    color=rgb.flatten(1,2)[view,p].float()/255
    uv=torch.stack([p%w,p//w],-1).float()
    dirs=torch.cat([(uv-principal)/f,torch.ones_like(uv[...,:1])],-1)
    R=t[:,:3,:3]
    origin=t[:,:3,3]
    rays=torch.einsum("nijk,nlk->nijl",dirs,R)
    pos=rays*d[...,None]+origin[:,None,None]
    candidate=(d>0)&(score[...,None]>.035)
    # The closest active element of the old map is an explicit fourth participant.
    old=np.flatnonzero(g[:,10]>0)
    dist,ix=cKDTree(g[old,:3]).query(pos[:,:,0].cpu().numpy(),workers=2)
    addr=torch.tensor(old[ix],device=z.device)
    prev=torch.tensor(g,device=z.device)[addr]
    close=(torch.tensor(dist,device=z.device)<.09)&candidate[:,:,0]
    xyz=torch.cat([prev[:,:,None,:3],pos],2)
    rays=torch.cat([rays[:,:,:1],rays],2)
    colors=torch.cat([prev[:,:,None,11:],color],2)
    active=torch.cat([close[:,:,None],candidate],-1)
    cost=torch.cdist(origin,origin)+1.5*(1.-R[:,:,2]@R[:,:,2].T)
    cost.fill_diagonal_(torch.inf)
    near=cost.argsort(dim=-1,stable=True)[:,:VIEWS]
    assert torch.all(near!=view[:,:,0])
    world=xyz[:,:,:,None]-origin[near][:,None,None]
    camera=torch.einsum("ntbvi,nvij->ntbvj",world,R[near])
    depth=camera[...,2]
    u,v=(camera[...,:2]*f/depth[...,None].clamp_min(.1)+principal).round().long().unbind(-1)
    inside=(u>=0)&(u<w)&(v>=0)&(v<h)&(depth>.1)
    jj=near[:,None,None]
    pix=(u+w*v).clamp(0,w*h-1)
    observed=z.flatten(1)[jj,pix]
    actual=rgb.flatten(1,2)[jj,pix].float()/255
    valid=inside&(observed>0)&active[...,None]
    error=observed-depth
    tol=(.015+.003*depth.square()).clamp_max(.07)
    agree=(error.abs()<=tol)&valid
    through=(error>.1)&valid
    occluded=(error<-.1)&valid
    confidence=valid.float()/(1+(error/tol)**2)
    weight=confidence*((error.abs()<.10)&valid)
    # Source camera left twist around its optical centre, local axial motion.
    axis=R[near][...,2][:,None,None]
    J=torch.cat([axis.expand_as(world),torch.cross(xyz[...,None,:]-origin[:,None,None,None],
             axis.expand_as(world),dim=-1)*.5],-1)
    tangent=(rays[...,None,:]*axis).sum(-1)
    residual=error.clamp(-.10,.10)/.02
    geom=torch.stack([valid.float().mean(-1),agree.float().mean(-1),through.float().mean(-1),
          occluded.float().mean(-1),confidence.mean(-1),(weight*residual).mean(-1),
          (weight*residual.abs()).mean(-1),((actual-colors[:,:,:,None]).abs().mean(-1)*confidence).mean(-1)],-1)
    # A pass-through ray differs from an unmeasured flank.
    transverse=uv[:,:,2]-uv[:,:,1]
    a=torch.atan2(transverse[...,1],transverse[...,0])
    tangent_dir=torch.stack([-torch.sin(a),torch.cos(a)],-1)
    q=Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]]
    base_features=torch.cat([geom.flatten(2),colors.flatten(2),active.float(),d/4,
                (d[...,1:]-d[...,:1]).clamp(-1,1),prev[...,7:10]*30,prev[...,10:11],
                score[...,None]/2,tangent_dir,dirs[:,:,0,:2]],-1)
    assert base_features.shape[-1]==62,base_features.shape
    # New surfaces require independent support or an actual foreground jump.
    eligible=(agree[:,:,1:].any(-1)|((score>1.)[:,:,None]&~through[:,:,1:].any(-1)))&candidate
    items=dict(features=base_features,xyz=xyz,rays=rays,rgb=colors,active=active,eligible=eligible,
               weight=weight,error=residual,J=J,derivative=tangent,old=addr,angle=a,scale=d/f.prod().sqrt(),
               rot=torch.as_tensor(q,dtype=torch.float),origin=origin,field=torch.tensor(g),score=score)
    if resident:
        return {key:value.cuda().contiguous()for key,value in items.items()}
    return {key:value.cpu().contiguous()for key,value in items.items()}


def packet(name):
    source=BANK/name
    items=build(*inputs(source))
    dest=DEST/name
    dest.mkdir(parents=True,exist_ok=True)
    assert all(torch.isfinite(q).all()for q in items.values())
    temp=dest/"bank.part"
    torch.save(items,temp)
    temp.replace(dest/"bank.pt")
    record=dict(source=sha(source/"seal.json"),data=sha(dest/"bank.pt"),frames=len(items["features"]),
                active=int(items["active"].sum()),eligible=int(items["eligible"].sum()),points=len(items["field"]))
    atomic(dest/"seal.json",record)
    print(name,record["frames"],record["active"],record["eligible"])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        torch.set_num_threads(1)
        for case in sys.argv[1:]:
            packet(case)
    else:
        assert not json.loads((ROOT/"receipts/sources.json").read_text())["failed"]
        groups=[list(CASES+DEV)[i::5]for i in range(5)]
        run("packets",{str(i):(set(),"v5_packets",batch,[f"packets/{s}/seal.json"for s in batch])
                          for i,batch in enumerate(groups)},5)
