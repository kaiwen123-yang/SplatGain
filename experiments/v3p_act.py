"""One proposed edit ledger, one observed outcome per activated pair, exact replay on retention."""
from pathlib import Path
from copy import copy
import torch,numpy as np
from splatgain.anisotropic import Gaussians
from splatgain.v3p_rays import G,K,BIRTH,Packet,camera,packet
from splatgain.v3p_solve import proposal,select,subset,realize,initial,allocation
from experiments.v3p_protocol import DATA,ingest,record
from experiments.v3o_stream import actual_view,evidence
from experiments.v3m_labels import measure
from splatgain.v3_learn_data import packed,project,visibility
from experiments.v3h_learn_pair_render import image


def cached(s,i,rec):
    info=torch.load(DATA/f'prefix/{s}/{i}.ray',weights_only=True,map_location='cpu')
    return Packet(rec['x'],src=rec['src'],**info)


def apply(state,x,edit):
    use=edit['use']
    idx=x['ids'][use]
    inverse=x['ids'][edit['revoke']]
    count=len(state.counts)
    additions=edit['children']
    child_count=len(additions)
    if not len(idx) and not child_count:return state
    assert len(idx)==len(idx.unique()) and int(idx.max())<count
    assert torch.equal(state.field.center[idx],x['p'][use,:3])
    dst=copy(state)
    dst.counts=np.r_[state.counts,np.ones(child_count,dtype=np.int64)]
    dst.counts[inverse.numpy()]-=1
    if np.any(dst.counts<1):raise ValueError('unbacked withdrawal')
    def attrib(p):
        return dict(center=p[:,:3],orientation=p[:,3:12].reshape(-1,3,3),
                    log_scale=p[:,12:15],opacity_logit=p[:,15],rgb=p[:,16:])
    born=attrib(additions)
    out={}
    for k,v in attrib(edit['points'][use]).items():
        out[k]=torch.cat([getattr(state.field,k),born[k]],0)
        out[k][idx]=v
    dst.field=Gaussians(ids=torch.arange(count+child_count),**out)
    return dst


def commit_sources(ledger,book,x,edit):
    active=x['ids'][edit['use']]
    revoked=x['ids'][edit['revoke']]
    ledger.active[active]=False
    book.remove(revoked.numpy())
    # A split inherits a measured contributor, not an invented frame. Tentative children never enter the ledger.
    ids=edit['parents'].numpy()
    witness=book.last[ids]
    book.born=np.r_[book.born,witness]
    book.last=np.r_[book.last,witness]


def field_effect(v,left,right):
    owner=torch.arange(G).repeat_interleave(2)
    return evidence(dict(owner=owner),v,left,right)


def observe(state,trial,x,mid,end):
    first=field_effect(*actual_view(state,trial,x,mid))
    a=ingest(state,mid)
    b=ingest(trial,mid)
    late=field_effect(*actual_view(a,b,x,end))
    return .5*(first+late)


def exposed(plan,witness):
    indicator=allocation(plan)
    # Invisible proposals carry neither gains nor harm. One or zero outcomes per group, including training.
    return torch.cat([indicator[:,:,None],torch.log1p(2*witness[:,None,:])*indicator[:,:,None]],2)


def decide(p,net,birth=True,frozen=False):
    f=p.inputs
    if frozen:f=dict(f,allow=torch.tensor(0.))
    if net is None:
        par=torch.zeros(G,9)
        score=proposal(f,par,initial(f,birth))[0]
    else:
        device=next(net.parameters()).device
        score,par,*_=net({k:v.to(device) for k,v in f.items()},birth=birth)
        score,par=score.cpu(),par.cpu()
    plan=select(score,f['legal'],birth=birth)
    return plan,par,score


def review(p,net,plan,observed,birth=True,frozen=False,blind=False):
    instant=(observed[:,0]-observed[:,1]).asinh()
    score=instant
    if net is not None and not blind:
        device=next(net.parameters()).device
        f=p.inputs
        if frozen:f=dict(f,allow=torch.tensor(0.))
        y=net({k:v.to(device) for k,v in f.items()},exposed(plan,observed).to(device),birth=birth)[0].cpu()
        score=instant+.35*y[torch.arange(G),plan.clamp_min(0)]
    kept=subset(plan,score,birth)
    assert torch.all((kept<0)|(kept==plan))
    return kept,score


def evaluate_first(state,p,plan,par,mid,end,frozen=False):
    edit=realize(p,plan,par,frozen)
    live=apply(state,p.x,edit)
    observed=observe(state,live,p.x,camera(mid,edit['delta']),end)
    return edit,observed
