"""Local spatial rays co-observing the same physical surface across several cameras."""
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F
from .v7_observe import render,packet
from .v7_bounds import separate
from .v7_replenish import camera

# A single forward pass sees 16x16 contiguous rays in each view.
SIDE=16
COUNT=SIDE**2
WINDOWS=40
KEYS=("features","views","legal","match","id","J","L","A","B","obs","before",
      "available","known","resid","main","px","ed","opacity","depth")


def tile_ids(obs,depth,k,T,windows=WINDOWS):
    n,h,w=depth.shape
    rows=(h-8)//SIDE
    cols=(w-8)//SIDE
    assert windows<=rows*cols
    q=obs[...,9]*(1.+2.*obs[...,10])+obs[...,8]*.12
    weight=F.avg_pool2d(q[:,4:4+rows*SIDE,4:4+cols*SIDE],SIDE,SIDE).flatten(1)
    stable=(torch.arange(rows*cols,device=q.device).long()*1664525+1013904223)&65535
    order=(weight+stable.float()/65536.*1.e-5).argsort(dim=1,descending=True,stable=True)[:,:windows]
    top=(order//cols)*SIDE+4
    left=(order%cols)*SIDE+4
    ids=torch.arange(COUNT,device=q.device)
    sites=(top[...,None]+ids//SIDE)*w+left[...,None]+ids%SIDE
    # A one-to-one assignment reorders tiles; it cannot add, duplicate or remove a pixel.
    src=torch.arange(n,device=q.device)[:,None,None]
    z=obs[...,0].flatten(1)[src,sites]
    d=depth.flatten(1)[src,sites]
    z=torch.where(z>.3,z,d)
    z=torch.where(z>.3,z,float("nan")).nanmedian(-1).values.nan_to_num(1.)
    centers=torch.stack([(left+7.5-k[2])/k[0],(top+7.5-k[3])/k[1],z*0.+1.],-1)*z[...,None]
    pose=z.new_tensor(T)
    centers=pose[:,None,:3,3]+centers@pose[:,:3,:3].transpose(1,2)
    ref=n//2
    cost=torch.cdist(centers[ref:ref+1],centers).cpu().numpy()
    ranking=np.arange(windows)
    penalty=.10*abs(ranking[:,None]-ranking)/windows
    permutation=np.stack([linear_sum_assignment(c+penalty)[1]for c in cost])
    picked=sites[src[...,0],torch.tensor(permutation,device=q.device)]
    assert picked.shape==(n,windows,COUNT)
    return picked.flatten(1)


def select(t,idx):
    frames=torch.arange(len(t),device=t.device)[:,None]
    return t.flatten(1,2)[frames,idx]


def optics(field,k,T,obs,idx):
    K,V=camera(k,T,field)
    parts=[]
    for i in range(0,len(T),5):
        sl=slice(i,i+5)
        near,far=obs[sl,...,0],obs[sl,...,1]
        cut=near+.55*(far-near)
        _,_,meta=render(field,V[sl],K,*obs.shape[1:3])
        y=separate(meta,cut)
        parts.append(torch.stack([select(v,idx[sl])for v in y],-1))
    return torch.cat(parts)


def texture(rgb,idx):
    n,h,w=rgb.shape[:3]
    offset=idx.new_tensor([v*u for u in (1,w) for v in (-3,-1,1,3)])
    frame=torch.arange(n,device=rgb.device)[:,None,None]
    color=rgb.flatten(1,2)[frame,idx[...,None]+offset].float()/255.
    diff=color-select(rgb,idx).float()[:,:,None]/255.
    return diff.flatten(-2)


@torch.no_grad()
def extract(c,z,k,T,g,obs,aux,windows=WINDOWS):
    rgb=torch.tensor(c,device=g.device).contiguous()
    depth=torch.as_tensor(z.astype("f")/5000.,device=g.device)
    idx=tile_ids(obs,depth,k,T,windows)
    alternative=torch.where((obs[...,8]>.5)&(obs[...,0]>.3),obs[...,0],depth)
    b=packet(c,z,k,T,g,samples=idx,proposal=alternative,prepared=(depth,rgb))
    raw=select(depth,idx)
    options=select(obs,idx)
    hints=select(aux,idx)
    measured=optics(g,k,T,obs,idx)
    tau,Fz,B,R=measured.unbind(-1)
    near,far=options[...,0],options[...,1]
    px=torch.arange(COUNT,device=idx.device)
    local=torch.stack([px%16,px//16],1)/7.5-1.
    local=local.repeat(windows,1)[None].expand(len(T),-1,-1)
    coordinates=torch.stack([tau.asinh(),B,(Fz-near).clamp(-.2,.2)*5.,(R-far).clamp(-.2,.2)*5.,
          (raw-near).clamp(-.2,.2)*5.,(raw-far).clamp(-.2,.2)*5.,(raw>.3).float(),
          (b["ed"]-near).clamp(-.2,.2)*5.,(b["ed"]-far).clamp(-.2,.2)*5.,b["opacity"]],-1)
    vision=torch.cat([options.asinh(),hints.asinh(),coordinates,texture(rgb,idx),local],-1)
    assert vision.shape[-1]==58
    return dict({k:b[k] for k in KEYS},image=vision,layers=measured,proposal=options,measured=raw)


def split(pack):
    for key,v in pack.items():
        if v.ndim<2 or v.size(1)%COUNT:
            raise ValueError(key)
    return {key:v.unflatten(1,(-1,COUNT)).transpose(0,1).contiguous()for key,v in pack.items()}


def prepare(pack,ids):
    """Extract exactly one tile per view. Replace the full map by the active address cardinality."""
    if isinstance(ids,int):
        out={k:t[ids]for k,t in pack.items()}
    else:
        ar=torch.arange(pack["id"].shape[1],device=pack["id"].device)
        out={k:t[ids,ar]for k,t in pack.items()}
    out={k:t.float()if t.dtype==torch.float16 else t for k,t in out.items()}
    # No attributes of a future field are used. The solver only needs the extent for allocation.
    out["g"]=out["features"].new_empty(out["id"].numel(),0)
    _,out["id"]=torch.unique(out["id"],return_inverse=True)
    return out
