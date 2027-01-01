"""Hard writing-side visibility vetoes. No target or development query enters selection."""
from hashlib import sha256
import numpy as np
import torch
from .v5_wire import HEADER,TYPE,decode


def remove(raw,veto):
    src=decode(raw)
    if veto.dtype!=np.bool_ or veto.shape!=(len(src),):
        raise ValueError("invalid veto mask")
    if (veto & (src[:,10]==0)).any():
        raise ValueError("cannot remove a silent anchor")
    body=bytearray(raw[:-32])
    view=np.frombuffer(body,dtype=TYPE,count=len(src),offset=HEADER.size)
    view["rgba"][veto,0]=0
    out=bytes(body)+sha256(body).digest()
    src[veto,10]=0.
    if not np.array_equal(decode(out),src):
        raise ValueError("unintended field change")
    return out


def roll_active(active,removed):
    assert not (removed & ~active).any()
    mask=np.zeros_like(active)
    mask[active]=np.roll(removed[active],int(active.sum())//2)
    assert mask.sum()==removed.sum()
    return mask


def collisions(before,after,measured):
    valid=(measured>=.30)&(measured<=8.)
    err=before.double()-measured.double()
    trial=after.double()-measured.double()
    near=valid & (after>0) & (trial<-.1) & ~((before>0)&(err<-.1))
    harm=valid & (before>0) & (err.abs()<=.1) & ((trial.abs()>.1)|(after<=0))
    return near|harm


@torch.no_grad()
def veto(raw,t,k,z,base,peak):
    from .v9_peaks import separate,rule
    V=torch.linalg.inv(t)
    K=t.new_tensor([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    active=decode(raw)[:,10]>0.
    removed=np.zeros_like(active)
    candidate=raw
    rounds=0
    while True:
        model=torch.as_tensor(decode(candidate),device=z.device)
        reject=torch.zeros(len(model),device=z.device,dtype=torch.bool)
        for j in range(0,len(t),6):
            sl=slice(j,j+6)
            out,_=separate(model,V[sl],K,*z.shape[1:],peak)
            pred,updated=rule(out,base[sl],.70)
            bad=updated & collisions(base[sl],pred,z[sl])
            # Use a sentinel at index N, then drop it. Scatter remains dense
            # without synchronising the CPU for each chunk's nonzero count.
            indices=torch.where(bad,out[...,7].long(),len(model))
            seen=torch.zeros(len(model)+1,device=z.device,dtype=torch.int32)
            seen.scatter_add_(0,indices.flatten(),torch.ones_like(indices,dtype=torch.int32).flatten())
            reject |= seen[:-1]>0
        mask=reject.cpu().numpy()
        if not mask.any():
            break
        assert not (mask & (removed|~active)).any()
        removed |= mask
        rounds+=1
        candidate=remove(raw,removed)
    control=remove(raw,roll_active(active,removed))
    return candidate,control,dict(active=int(active.sum()),vetoed=int(removed.sum()),passes=rounds)
