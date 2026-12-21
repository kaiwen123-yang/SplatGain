"""A six-branch, equal-cost counterfactual. The proposal API cannot read the review or the future."""
import torch
from .v3p_rays import BIRTH, G
from .v3r_policy import compare, charge
from .v3q_policy import allocate

NAMES = ('D', 'L', 'A', 'LA', 'P', 'LAP')

def choices(p):
    """Swap up to 4 sites across the quota boundary and 4 other ambiguous actions.
    A and L commute on the initial ledger. Re-solving and reviewing them need not.
    """
    legal = p.inputs['legal']
    q, neutral = compare(p, 'd', None)
    assert q.shape == legal.shape and torch.isfinite(q).all()
    d = allocate(q, legal)
    rows = torch.arange(G)
    active = d >= 0
    price = q[rows, d.clamp_min(0)]
    loc = d.clone()
    unused = ~active & legal.any(1)
    # Rank proposals within each cost class. Never compare a 2-row swap with a 3-row swap.
    candidates = []
    for low, high in ((0, BIRTH), (BIRTH, q.shape[1])):
        best, mode = q[:, low:high].masked_fill(~legal[:, low:high], -torch.inf).max(1)
        chosen = torch.where((d >= low) & (d < high))[0]
        spare = torch.where(unused & best.isfinite())[0]
        drop = chosen[price[chosen].argsort(stable=True)]
        take = spare[best[spare].argsort(descending=True, stable=True)]
        for i, j in zip(drop[:4].tolist(), take[:4].tolist()):
            candidates.append((float(price[i]-best[j]), i, j, int(mode[j]+low)))
    used = set()
    for _, i, j, a in sorted(candidates):
        if len(used) == 4: break
        if j in used: continue
        used.add(j)
        loc[i], loc[j] = -1, a
    same_class = (torch.arange(q.shape[1]) >= BIRTH)[None] == (d[:,None] >= BIRTH)
    other = legal & same_class & (torch.arange(q.shape[1])[None] != d[:,None])
    best, alt = q.masked_fill(~other,-torch.inf).max(1)
    ids = torch.where(active & (loc == d) & best.isfinite())[0]
    ids = ids[(price[ids]-best[ids]).argsort(stable=True)[:4]]
    act, both = d.clone(), loc.clone()
    act[ids] = both[ids] = alt[ids]
    # P changes bounded continuous trust only, using observed opposing evidence on the two views.
    metric = p.inputs['metric'][rows, d.clamp_min(0)]
    mixed = (2*metric.min(1).values/(metric.sum(1)+.05)).clamp(0.,1.)
    risk = mixed*active
    par = neutral.clone()
    par[:,0] = -risk
    par[:,1:3] = risk[:,None]
    par[:,3:] = risk.sum()/active.sum().clamp_min(1)
    plans = torch.stack([d, loc, act, both, d, both])
    params = torch.stack([neutral]*4+[par,par])
    for z in plans:
        assert charge(z)==64 and legal[z>=0,z[z>=0]].all()
        assert int((z>=BIRTH).sum())==int((d>=BIRTH).sum())
    assert not ((loc!=d)&(act!=d)).any()
    return plans,params,q
