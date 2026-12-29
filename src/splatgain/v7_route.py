"""Bounded support windows for applying the same multi-view assignment to longer sequences."""
import torch
from .v7_windows import extract,split
from .v7_fused import observe
from .v7_reveal import geometry
from .v7_replenish import candidates
from .v7_service import pose_features


def batches(count,maximum=18):
    if count<7 or maximum<7:
        raise ValueError("requires at least seven cameras")
    for begin in range(0,count,maximum):
        end=min(begin+maximum,count)
        first=max(0,end-maximum)
        yield slice(first,end),slice(begin-first,end-first)


def compress(obs,patch):
    # The release decision is identically zero outside possible rear-layer support.
    # Network features are extracted before this lossless masking for the write step.
    address=(obs[...,8]>.5).flatten().nonzero().flatten()
    vals=torch.cat([obs.view(-1,14)[address],patch.view(-1,8)[address]],-1)
    return (address.int(),vals.contiguous())


def expand(values,depth):
    pos,x=values
    # Allocate separately so later broadcast masks do not materialize the feature stack.
    obs=depth.new_zeros(*depth.shape,14)
    tex=depth.new_zeros(*depth.shape,8)
    obs.view(-1,14)[pos.long()]=x[:,:14].float()
    tex.view(-1,8)[pos.long()]=x[:,14:].float()
    return obs,tex


@torch.no_grad()
def regions(c,z,k,T,g,edges,*,tiles=8,cap=1200):
    rgb=torch.tensor(c,device=g.device).contiguous()
    depth=torch.as_tensor(z.astype("f")/5000.,device=g.device)
    if depth.numel()>=2**31:
        raise ValueError("image count exceeds the supported address space")
    obs,hints=observe(rgb,depth,k,T,g,compact=True)
    growth=geometry(rgb.float()/255.,depth,k,T,obs,cap=cap)
    body=torch.cat([g,growth])
    rear,padding=candidates(body,k,T,depth,rgb,obs,hints)
    candidate=torch.cat([body,rear,padding])
    b=extract(c,z,k,T,candidate,obs,hints,windows=tiles)
    pack=split(b)
    pack["motion"]=torch.tensor(pose_features(T,edges),device=g.device)
    packed={name:t.half()if t.dtype==torch.float32 else t for name,t in pack.items()}
    intervals=compress(obs,hints)
    return candidate,packed,intervals,(len(g),len(growth),len(rear),len(padding))


@torch.inference_mode()
def evaluate(net,packed,variant="live",tiles=None):
    count=packed["id"].size(1)
    n=packed["id"].size(0) if tiles is None else min(tiles,packed["id"].size(0))
    stats=[];pose=[]
    for i in range(n):
        pieces=[];motions=[]
        for blocks,retain in batches(count):
            b={k:(v[blocks] if k=="motion"else v[i,blocks])for k,v in packed.items()}
            b={k:t.float()if t.dtype==torch.float16 else t for k,t in b.items()}
            b["g"]=b["features"].new_empty(b["id"].numel(),0)
            _,b["id"]=torch.unique(b["id"],return_inverse=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred=net(b,variant)
            optical=torch.stack([pred[k].sigmoid()for k in ("open","support","birth","opacity")],-1)
            values=torch.cat([pred["prob"],optical,pred["utility"],pred["uv"]],-1)
            pieces.append(values[retain].half())
            motions.append(pred["x"][retain])
        stats.append(torch.cat(pieces))
        pose.append(torch.cat(motions))
    def flat(k):
        return packed[k][:n].transpose(0,1).flatten(1,2).contiguous()
    return dict(px=flat("px"),old=flat("id"),match=flat("match"),pose=torch.stack(pose),
                stats=torch.cat(stats,1))
