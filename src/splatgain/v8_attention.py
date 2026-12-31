"""Intervene only in the influence bias, after all other candidate and camera computations."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F


VARIANTS=("live","zero","reverse","shift","four","sixteen","none")


def change(bias,mode):
    if mode=="none":
        return None
    if mode=="shift":
        return bias.roll(1,-1)
    if mode=="live":
        return bias
    factor={"reverse":-1.,"zero":0.,"four":4.,"sixteen":16.}
    return factor[mode]*bias


def variation(logit,bias):
    p=logit.softmax(-1)
    q=(logit+bias).softmax(-1)
    distance=.5*(q-p).abs().sum(-1)
    cap=((bias.amax(-1)-bias.amin(-1))*.25).tanh()
    return distance,cap


@torch.no_grad()
def distribution(module,x,prior):
    """Evaluate local weight displacement with common Q,K,V, plus the actual attention kernel."""
    b,n,width=x.shape
    h=module.heads
    q,k,v=module.proj(module.norm(x)).view(b,n,3,h,-1).permute(2,0,3,1,4).unbind(0)
    mask=(module.scale[None,:,None,None]*prior[:,None]).to(q.dtype)
    current=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
    removed=F.scaled_dot_product_attention(q,k,v,attn_mask=torch.zeros_like(mask))
    with torch.autocast(x.device.type,enabled=False):
        bias=mask.float()
        a=q.float()@k.float().transpose(-1,-2)/q.shape[-1]**.5
        tv,upper=variation(a,bias)
        disagreement=(a.argmax(-1)!=(a+bias).argmax(-1))
        base=current.float().norm(dim=-1)
        diff=(current.float()-removed.float()).norm(dim=-1)
        # A separate double-precision test checks the bound near zero.
        if (tv>upper+2.e-6).any() or not torch.isfinite(tv).all():
            raise ArithmeticError("attention displacement violates its finite-logit bound")
        return dict(rows=tv.numel(),sum_tv=tv.double().sum(),sum_bound=upper.double().sum(),
                    max_tv=tv.max(),max_bound=upper.max(),max_gap=(tv-upper).max(),
                    zero=int((upper==0.).sum()),over01=int((tv>.01).sum()),
                    over10=int((tv>.1).sum()),switched=int(disagreement.sum()),
                    output_equal=int((diff==0.).sum()),sum_output2=base.square().double().sum(),
                    sum_delta2=diff.square().double().sum(),bias_l1=bias.abs().double().sum(),
                    elements=bias.numel())


def collapse(records):
    if not records:
        raise ValueError("no downstream attention received the influence")
    result={}
    for k in records[0]:
        values=[v[k] for v in records]
        if isinstance(values[0],int):
            result[k]=sum(values)
        else:
            result[k]=float(torch.stack(values).max()if k.startswith("max_")else torch.stack(values).sum())
    return result


@contextmanager
def intervene(model,mode,diagnose=False):
    """A pre-hook preserves the weights, data, camera system and physical writer."""
    if mode not in VARIANTS or model.solver.kind!="joint" or model.solver.mode!="odds":
        raise ValueError("requires the fixed protected model")
    records={i:[]for i in (3,4,5)}
    handles=[]
    def hook_for(i):
        def hook(module,args):
            x,kind,bias=args
            if kind!="joint"or bias is None:
                raise RuntimeError("missing influence at downstream block")
            if diagnose:
                records[i].append(distribution(module,x,bias))
            return x,kind,change(bias,mode)
        return hook
    try:
        for i in records:
            handles.append(model.solver.blocks[i].register_forward_pre_hook(hook_for(i)))
        yield records
    finally:
        for h in handles:
            h.remove()
