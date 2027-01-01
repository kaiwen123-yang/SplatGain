"""Paired physical foreground sites, with a separate witness for both flanks."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from .v9_options import HYP, compete, combine, neighbours, statistics
from .v9_strips import nominate, assemble, witnesses, evidence
from .v5_wire import encode, decode


def quantized(bank):
    # Same global extrema as the two silent bound points used on final delivery.
    x = bank.reshape(-1, 14)
    return torch.as_tensor(decode(encode(x.cpu().numpy())), device=x.device).reshape_as(bank)


def projected_pairs(rows, valid, base, p, t, k, labels, shift=0):
    """Complete unpaired incoming proposals in their own pinhole image.

    Reject grazing disagreement and inconsistent foreground separation.
    Keep at most one incoming owner per old observation. The 24 px
    translation is a spatial negative control with identical lookup budget.
    """
    old = torch.where(labels[p["camera"]] == 0)[0]
    pending = torch.where(valid[:,1] & ~valid[:,0])[0]
    result, mask = rows.clone(), valid.clone()
    if not len(pending) or not len(old):
        return result, mask
    new = rows[pending,1]
    cloud = base[:,:3]
    tree = cKDTree(cloud[old].cpu().numpy())
    cam = p["camera"][new]
    offset = t[cam,:3,0]*(shift*p["z"][new,1]/k[0])[:,None]
    desired = cloud[new]+offset
    _, ind = tree.query(desired.cpu().numpy(), k=min(8,len(old)), workers=2)
    candidates = old[torch.as_tensor(ind,device=old.device).view(len(new),-1)]
    prior_cam = p["camera"][candidates]
    vec = (cloud[candidates]-desired[:,None,:]) @ t[cam,:3,:3]
    length = p["z"][new,1,None]
    screen = torch.linalg.vector_norm(vec[...,:2]*t.new_tensor(k[:2]),dim=-1) / length
    gap = vec[...,2].abs()
    alignment = (t[prior_cam,:3,2] * t[cam,None,:3,2]).sum(-1)
    # Compare foreground-to-background separations up to a reversal of the bracket.
    widths = (p["z"][:,[0,2]]-p["z"][:,1,None]).sort(1).values
    sides = (widths[candidates] - widths[new,None]).abs().amax(-1)
    ok = (screen <= 4.) & (gap <= .055) & (alignment >= .80) & (sides <= .30)
    score = screen + 50.*gap + 3.*sides
    idx = score.masked_fill(~ok, torch.inf).argmin(1)
    match = candidates.gather(1,idx[:,None]).flatten()
    take = ok.any(1)
    # Link one old observation to at most one new proposal, including existing exact pairs.
    taken = torch.zeros(len(base),device=base.device,dtype=torch.bool)
    taken[rows[valid[:,0],0]] = True
    take &= ~taken[match]
    ii = torch.arange(len(new),device=base.device)
    first = ii.new_full((len(base),),len(new))
    first.scatter_reduce_(0,match[take],ii[take],"amin")
    chosen = take & (first[match]==ii)
    result[pending[chosen],0] = match[chosen]
    mask[pending[chosen],0] = True
    return result, mask


def proposals(source, cap=8192):
    t,k,z,c,labels = source
    p = nominate(z,c)
    raw = witnesses(t,k,z,labels,p)
    zero = labels.new_zeros(len(t))
    ids = torch.arange(len(p["camera"]),device=z.device)
    base = assemble(p,t,k,ids,zero)[:,1].contiguous()
    quality = evidence(raw[:,0]).sigmoid()
    rows, valid, owner = compete(base,quality,p["camera"],labels[p["camera"]],cap)
    exact = valid.all(1)
    _, placebo = projected_pairs(rows,valid,base,p,t,k,labels,24)
    rows, kept = projected_pairs(rows,valid,base,p,t,k,labels)
    old,new = rows.unbind(1)
    both = kept.all(1)
    # An old-only site was already attached to its own camera. Preserve that convention.
    assert ((~kept[:,0]) | (labels[p["camera"][old]]==0)).all()
    assert ((~kept[:,1]) | (labels[p["camera"][new]]==1)).all()
    assert (exact <= both).all()
    previous = base[old,None].expand(-1,HYP,-1)
    fresh = torch.stack([assemble(p,t,k,new,zero+h)[:,1]for h in range(HYP)],1)
    merged = combine(previous,fresh)
    # Cap the fused footprint along the old occluding axis at the tighter width.
    merged[...,7] = torch.minimum(previous[...,7],fresh[...,7])
    bank = quantized(torch.stack((previous,fresh,merged),2))
    info = dict(sites=len(rows), exact=int(exact.sum()), paired=int(both.sum()),
                shifted=int(placebo.all(1).sum()), old=int(kept[:,0].sum()), new=int(kept[:,1].sum()))
    return bank, torch.cat((kept,both[:,None]),1),owner,p["camera"][rows],raw[rows],info


def packet(source, reference, cap=8192):
    t,k,z,rgb,labels = source
    bank,valid,owner,origin,support,info = proposals(source,cap)
    ix = neighbours(t,labels,owner,origin)
    assert not (ix[:,:,None]==origin[:,None]).any()
    x,obs = statistics(bank,t,k,z,rgb,reference,ix)
    # Two brightness-invariant flank witnesses and counterevidence from observed free space.
    old = support[:,0,:1].expand(-1,HYP,-1)
    new = support[:,1]
    witness = torch.stack((old,new,torch.minimum(old,new)),2)
    x[...,12] = witness[...,:2].amin(-1).log1p()
    x[...,13] = witness[...,:2].amax(-1).log1p()
    x[...,19] = witness[...,3].log1p()
    assert torch.isfinite(x).all() and torch.isfinite(obs).all()
    assert torch.equal(x[:,0,0,None].expand(-1,HYP,-1),x[:,:,0])
    info["two_sides"] = int(((x[...,12] > .05) & valid[:,None]).any(2).any(1).sum())
    return dict(bank=bank, x=x, obs=obs, owner=owner, valid=valid, origin=origin),info
