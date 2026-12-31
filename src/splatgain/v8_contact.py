"""Visibility-conditioned foreground and support-plane training. The editor never takes a mask."""
import torch
from torch.nn import functional as F
from splatgain.v7_observe import render
from splatgain.v8_optics import surface_cost
from splatgain.v8_rendered import quantize


def live_views(field, V, K):
    pic, alpha, _ = render(field,V,K,480,640)
    return pic[...,3],pic[...,:3],alpha[...,0]


def competition(first,fore,back):
    """Continuous training relaxation. The delivered map uses the hard 3-pixel neighbourhood rule."""
    z0,c0,a0 = first
    z1,c1,a1 = fore
    z2,c2,a2 = back
    admit = lambda opacity: torch.sigmoid((opacity-.5)*18.)
    above = lambda difference: torch.sigmoid(difference*48.)
    p0 = admit(a0)
    p1 = admit(a1) * (1.-p0*(1.-above(z0+.1-z1)))
    local, order = F.max_pool2d(p1[:,None],7,1,3,return_indices=True)
    depth = z1.flatten(1).gather(1,order.flatten(1)).view_as(z1)
    eligible = above(z0-depth+.1) * above(z2-z0-.03)
    p2 = admit(a2)*local[:,0]*above(z2-depth-.10)*(1.-p0*(1.-eligible))
    rest = (1.-p1)*(1.-p2)
    w = torch.stack([p1,(1.-p1)*p2,rest*p0],-1)
    unknown = rest*(1.-p0)
    z = torch.stack([z1,z2,z0],-1)
    def clear(c,a):
        return (c-.05*(1.-a[...,None]))/a.clamp_min(.35)[...,None]
    rgb = p1[...,None]*clear(c1,a1) + ((1.-p1)*p2)[...,None]*clear(c2,a2) + rest[...,None]*c0
    return w,unknown,z,rgb


def average(loss, weights):
    return (loss*weights).sum()/weights.sum().clamp_min(1.)


def objective(model, pair, packet, ref, *, protect=True):
    edited,_,actions = model(pair,packet)
    old,extra = quantize(edited,pair)
    half = len(extra)//2
    layers = [live_views(g,ref["V"],ref["K"]) for g in (old,extra[:half],extra[half:])]
    w,missing,z,rgb = competition(*layers)
    d,mask,valid = ref["z"],ref["mask"],ref["valid"]
    loss = (surface_cost(z,d[...,None])*w).sum(-1) + 1.65*missing
    before = ref["original"]
    good = (before>0)&((before-d).abs()<=.1)&valid
    residual = torch.where(before>0, surface_cost(before,d), 1.65)
    # Only newly introduced damage is charged here. Absence in the sensor is not negative.
    damage = average(F.relu(loss-residual), good)
    area = F.max_pool2d(mask[:,None].float(),11,1,5)[:,0] > 0
    whole = average(loss,valid)
    local = average(loss,area & valid)
    pixel = (rgb-ref["rgb"].float()/255.).abs().mean(-1)
    photo = average(pixel,area) + pixel.mean()
    idx = ref["triples"]
    if len(idx):
        z3 = z.reshape(-1,3)[idx]
        w3 = w.reshape(-1,3)[idx]
        near = z3[:,1,None,:]
        left = torch.sigmoid((z3[:,0,:,None]-near-.1)*36.)
        right = torch.sigmoid((z3[:,2,:,None]-near-.1)*36.)
        hit = torch.sigmoid((.10-(z3-d.flatten()[idx,None]).abs())*52.)*w3
        # Sum over the same central depth hypothesis on both sides.
        a = (hit[:,0,:,None]*left).sum(1)
        b = (hit[:,2,:,None]*right).sum(1)
        score = (hit[:,1]*a*b).sum(1)
        thin = -(.04+.96*score).log().mean()
    else:
        thin = loss.sum()*0.
    reg = actions.square().mean()
    final = .8*whole + .65*local + .12*thin + .65*photo + .02*reg
    if protect:
        final = final + 1.1*damage
    return final, torch.stack([v.detach()for v in (final,whole,local,thin,damage,photo,reg)])
