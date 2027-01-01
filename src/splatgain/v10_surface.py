"""Source-only fitting for depth signs, collateral damage and angular colour."""
import torch
from .v9_order import estimates, adjust
from .v9_trim import proposal, shift_field
from .v8_radiance import fit

A = ("base", "order", "reverse", "measured", "paired", "signed", "opposite", "rolled")
C = ("base", "trim", "strict", "trim_reverse", "trim_rolled", "return", "protected", "return_rolled")
D = ("base", "flat", "repeat", "visibility", "exposure", "joint", "dc", "invert")


def split_mask(labels):
    """Withhold every fifth exposure separately in each writing group."""
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("require two observed sources")
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for k in (0, 1):
        ids = torch.where(labels == k)[0]
        if len(ids) < 10:
            raise ValueError("too few exposures")
        mask[ids[4::5]] = True
    return ~mask, mask


def signed_update(moments):
    """Choose a sign for which each source predicts a quadratic decrease.

    The proposed displacement is a common tangent normal shift. We require
    support for the same sign from both groups and bound its magnitude by
    each group's own regularised optimum, staying on the increasing branch.
    """
    weight, _, grad, _, _ = moments.unbind(-1)
    step = grad / (weight + 2.)
    lo, hi = step.unbind(1)
    agree = (lo * hi > 0.) & (weight.amin(1) >= 1.)
    return torch.where(agree, lo.sign() * step.abs().amin(1).clamp_max(.04), 0.)


def signed_maps(g, moments):
    proposal = estimates(moments)
    safe = signed_update(moments)
    for name, delta in zip(A[1:], (proposal["order"], proposal["reverse"], proposal["measured"],
                                  proposal["both"], safe, -safe, safe.roll(len(g)//2)), strict=True):
        yield name, adjust(g, delta)


def transfer(g, votes, mode):
    """Contract the contradicted side and move its lost optical mass into supported core.

    Keep a strict ceiling on the peak, never place extra mass on a centre
    that fails the two-source measurement check. The sign and strength of
    the spatial contraction are determined before the compensation.
    """
    direction, scale = proposal(votes, {"strict":"strict", "trim_reverse":"reversed",
                                      "trim_rolled":"displaced"}.get(mode, "paired"))
    v = votes[:, :, 4].float()
    hit, free, _ = v.unbind(-1)
    support = (hit >= 2) & (hit > free * 2)
    protect = support.all(-1)
    if mode in ("protected", "return_rolled"):
        scale = torch.where(protect, scale, torch.zeros_like(scale))
    y, _ = shift_field(g, direction, scale)
    if mode in ("return", "protected", "return_rolled"):
        ratio = y[:, 7:9].prod(1)/g[:, 7:9].prod(1)
        requested = (g[:, 10] / ratio.clamp_min(.01) - y[:, 10]).clamp_min(0.)
        amount = torch.where(protect & (scale > 0.), requested, 0.)
        if mode == "return_rolled":
            amount = amount.roll(len(g)//2)
        y[:, 10] = (y[:, 10] + amount).clamp_max(1.)
    if not torch.isfinite(y).all():
        raise ArithmeticError("non-finite update")
    return y


def exposure_fit(pred, rgb, predicted_depth, observed_depth):
    """Fit a per-frame channel offset on jointly visible measured surfaces only."""
    seen = ((observed_depth >= .3) & (observed_depth <= 8.) & (predicted_depth > 0.) &
            ((predicted_depth - observed_depth).abs() <= .035))
    residual = pred.float() - rgb.float()/255.
    # A bounded robust mean avoids a few badly registered contours dominating a frame.
    w = seen[..., None] / (1. + (residual/.08).square())
    bias = (w*residual).sum((1,2))/(w.sum((1,2)) + 300.)
    bias = bias.clamp(-.06, .06)
    return bias, seen


def refit(pair, source, raw, lib):
    from .v8_radiance import collect, encode, HEADER
    from experiments.v8_radiance import draw
    t, k, z, c, _ = source
    fields = tuple(g for g, _ in pair)
    data = raw[HEADER.size:HEADER.size+HEADER.unpack_from(raw)[1]]
    old = torch.cat(fields)[:, 11:]
    code = torch.cat([q for g,q in pair])
    K = t.new_tensor([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    offsets, masks = [], []
    for j in range(0,len(t),4):
        i = slice(j,j+4)
        v = torch.linalg.inv(t[i])
        depth, pred = draw(pair,v,K,*z.shape[1:],torch.zeros(len(v),device=v.device,dtype=torch.bool))
        bias, visible = exposure_fit(pred, c[i], depth, z[i])
        offsets.append(bias)
        masks.append(visible)
    offset = torch.cat(offsets)
    mask = torch.cat(masks)
    adjusted = (c.float()+offset[:,None,None,:]*255.).round().clamp(0,255).byte()
    def emit(byte, slopes):
        return encode(data, byte.cpu().numpy(), slopes.cpu().numpy())
    byte = (255.*old).round().byte()
    yield "flat", emit(byte, torch.zeros_like(code))
    for name, use_offset, use_mask in (("repeat",False,False),("visibility",False,True),
                                        ("exposure",True,False),("joint",True,True)):
        colour = adjusted if use_offset else c
        depth = z.masked_fill(~mask, -1.) if use_mask else z
        # The native adjoint uses millimetres. Negative depths are vetoed by the v10 kernel.
        stats = collect(fields,t,k,depth*1000.,colour,lib,batch=2,anchored=True)
        x, q, _ = fit(stats, old, 3)
        yield name, emit(x,q)
        if name=="joint":
            const, _, _ = fit(stats,old,0)
            yield "dc", emit(const,torch.zeros_like(code))
    yield "invert", emit(byte, -code)
