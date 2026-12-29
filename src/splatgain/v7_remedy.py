"""Write-only inference for the G/H/I studies, with explicit restoration and utility channels."""
import torch
from .v7_route import batches
from .v7_write import unpack_record,shift_cameras,move,insert,permissions,project,PROFILES
from .v7_project import apply
from .v7_replenish import camera
from .v7_photomap import posterior
from .v7_renew import weight
from .v7_visits import votes
from .v7_rgb import correct


@torch.inference_mode()
def infer(net,packet,variant="live",tiles=None):
    # Packets are sensor features only. Reject whole packets rather than silently ignoring a label.
    if set(packet)&{"teacher","goal","reference","restore","cost","cause","target","object","effect","utility"}:
        raise ValueError("inference may not see targets")
    windows,count,width=packet["id"].shape
    device=next(net.parameters()).device
    if tiles is not None:
        windows=min(windows,tiles)
    if windows<=0 or width!=256:
        raise ValueError("a nonempty ordered sequence of 16 x 16 tiles is required")
    collection={}
    solutions=[]
    for j in range(windows):
        pieces={}
        frames=[]
        for sl,retain in batches(count):
            b={k:(v[sl]if k=="motion"else v[j,sl]).to(device=device,non_blocking=True)for k,v in packet.items()}
            b={k:x.float()if x.dtype==torch.float16 else x for k,x in b.items()}
            b["g"]=b["features"].new_empty(b["id"].numel(),0)
            _,b["id"]=torch.unique(b["id"],return_inverse=True)
            with torch.autocast(device.type,dtype=torch.bfloat16):
                out=net(b,variant)
            optical=torch.stack([out[k].sigmoid()for k in ("open","support","birth","opacity")],-1)
            values=dict(stats=torch.cat([out["prob"],optical,out["utility"],out["uv"]],-1))
            if "confidence"in out:
                values["confidence"]=out["confidence"].sigmoid()
            if "restoration"in out:
                values.update(restore=out["restoration"].softmax(-1),shift=out["shift"],effect=out["effect"],
                       member=out["membership"].sigmoid(),reward=out["weight"].sigmoid(),delta=out["delta"])
            for name,t in values.items():
                pieces.setdefault(name,[]).append(t[retain].half())
            frames.append(out["x"][retain])
        for name,items in pieces.items():
            collection.setdefault(name,[]).append(torch.cat(items))
        solutions.append(torch.cat(frames))
    def full(k):
        return packet[k][:windows].transpose(0,1).flatten(1,2).contiguous().to(device)
    result={name:torch.cat(items,1)for name,items in collection.items()}
    result.update(px=full("px"),old=full("id"),match=full("match"),pose=torch.stack(solutions))
    if "stereo"in packet:
        result["stereo"]=full("stereo")
    assert result["stats"].shape==(count,windows*width,13)
    assert all(t.isfinite().all()for t in result.values())
    return result


def displacement(field,r,policy="both"):
    ids=r["old"].long()
    eligible=r["match"]
    estimate=r["shift"].float()
    solved=r["delta"].float()
    membership=r["member"].float()
    expected=r["reward"].float()
    credit=r["effect"][...,1].float()
    role=r["restore"][...,2].float()
    weight=(membership*(.25+.75*role)*(.25+.75*expected)*torch.sigmoid(3.*credit))
    confidence=weight*eligible
    if policy=="shuffle":
        confidence=weight.roll(91,1)*eligible
    elif policy=="utility":
        confidence=r["stats"][...,2].float()*eligible
    # A repeated hit by the same camera does not create multiple independent votes.
    count=len(field)
    camera=torch.arange(len(ids),device=ids.device)[:,None].expand_as(ids)
    _,pair=torch.unique((camera*count+ids).flatten(),return_inverse=True)
    group=confidence.new_zeros(ids.numel()).index_add_(0,pair,eligible.float().flatten())
    w=confidence.flatten()/group[pair].clamp_min(1.)
    if policy=="predict":
        correction=estimate
    elif policy=="solve":
        correction=solved
    else:
        correction=.65*estimate+.35*solved
    correction=2.*torch.tanh(correction/2.)
    mass=w.new_zeros(count).index_add_(0,ids.flatten(),w)
    moment=field.new_zeros(count,3).index_add_(0,ids.flatten(),w[:,None]*correction.reshape(-1,3))
    return .02*moment/(.35+mass[:,None])


def prepare(field,r,ev,k,T,rgb,*,variant="live",adaptive=True):
    record=posterior(r)if adaptive and "confidence"in r else r
    y=unpack_record(record)
    y["match"]=r["match"]
    if variant in ("analytic","locked","norigid"):
        V=T
    else:
        V=shift_cameras(T,y["x"])
    f=field
    if variant not in ("analytic","locked","noold"):
        if "restore"in r and variant!="legacy":
            adjust=displacement(field,r,variant)
            f=field.clone()
            f[:,:3]+=adjust
        else:
            f=move(field,r["old"].long(),y,T)
    if variant not in ("analytic","locked","nonew"):
        f=insert(f,y,r["px"].long(),ev[0],V,k,rgb)
    return f,V,record,y


def reliability(base,f,parts,k,T,d,rgb,partition,exposure=None,law="posterior_care"):
    if sum(parts)!=len(f)or parts[0]!=len(base):
        raise ValueError("wrong geometry inventory")
    if exposure is None:
        exposure=votes(f,k,T,d,rgb,partition)
    if exposure.shape!=(len(f),2,12):
        raise ValueError("mismatched visit records")
    index=torch.repeat_interleave(torch.arange(len(parts),device=f.device),f.new_tensor(parts,dtype=torch.long))
    result=weight(exposure,len(base),index,law,base[:,10]>0.)
    active=base[:,10]>0.
    initial=exposure[:len(base)][active]
    risk=(initial[...,5].sum()/initial[...,1].sum().clamp_min(1.))
    return result,risk


def attenuate(field,base,factor,risk,mode="landmark"):
    # One state per old atom. New candidates are alpha-weighted, never silently culled from the budget.
    n=len(base)
    if mode=="none":
        return field
    if len(field)<len(factor)or len(factor)<n:
        raise ValueError("inconsistent proposal count")
    prob=factor[:n]
    add=factor[n:]
    if mode in ("landmark","strict","balanced","open"):
        t=torch.exp(-12.*risk)
        # Smooth attenuation at high disagreement, with a larger floor on coherent input.
        if mode=="landmark":
            add=t*torch.maximum(add,.75*t*t)+(1.-t)*add
            prob=prob*t
        if mode=="open":
            add=add*0.+t
        if mode=="strict":
            prob=prob*prob
    else:
        raise ValueError(mode)
    out=field.clone()
    out[:n,:3]=torch.lerp(base[:,:3],out[:n,:3],prob[:,None])
    out[:n,7:10]=torch.lerp(base[:,7:10].log(),out[:n,7:10].log(),prob[:,None]).exp()
    out[:n,10]=torch.lerp(base[:,10],out[:n,10],prob)
    out[n:len(factor),10]*=add.clamp(0.,1.)
    out[len(factor):,10]*=torch.exp(-16.*risk)
    return out


@torch.inference_mode()
def deliver(base,f,ev,rgb,d,k,T,r,*,variant="live",agreement=None,mode="none",profile="main",
            directional=False,adaptive=True,tint=True):
    g,V,record,y=prepare(f,r,ev,k,T,rgb,variant=variant,adaptive=adaptive)
    condition=permissions(y,r["px"].long(),ev[0],ev[1],profile=profile,variant=variant)
    if directional:
        from .v7_direction import accumulate,revise
        coefficients,counts=accumulate(g,ev,record,k,V,d,condition=condition)
        g,_,_=revise(g,coefficients,"centered"if directional=="centered"else "forward")
        del coefficients
    else:
        K,cameras=camera(k,V,g)
        matrix,counts=project(g,K,cameras,d,ev[0],condition)
        _,gain,penalty,keep=PROFILES[profile]
        g=apply(g,matrix,gain=gain,penalty=penalty,keep=keep)
    del condition
    if mode!="none":
        if agreement is None:
            raise ValueError("need independent visibility votes")
        g=attenuate(g,base,*agreement,mode=mode)
    if tint:
        g=g.clone()
        g[:,11:]=(g[:,11:]+.8*correct(g,base,k,T,(d,rgb))).clamp(0.,1.)
    return g,counts
