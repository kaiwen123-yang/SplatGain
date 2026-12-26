"""Hold positions fixed, budget projected transmittance by support in non-query frames."""
from pathlib import Path
from hashlib import sha256
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from experiments.v3w_data import directory, read, publish, load, on_disk, digest, MAIN, PUB

VARIANTS = ("half2","quarter2","area2","conf2","both2","area3","both3","both5","both8")


def optical_mass(alpha):
    # Integral of -log(1-alpha*exp(-r^2/2)) divided by 2*pi.
    total = alpha
    term = alpha
    for j in range(2,25):
        term = term*alpha
        total = total + term/(j*j)
    return total


def optical_width(alpha, support, stride):
    w = stride * torch.rsqrt(2*torch.pi*support.clamp_min(1.)*optical_mass(alpha).clamp_min(.05)/4.)
    return w.clamp(.36,.82*stride)


def evidence(data, g, counts, stride, batch=4):
    """Accumulate evidence from up to 48 camera neighbours at the map revision time."""
    T = data.T
    h = len(T)
    n = min(h,48)
    close = torch.cdist(T[:,:3,3],T[:,:3,3]) + 1.5*(1.-T[:,:3,2]@T[:,:3,2].T)
    views = close.topk(n,largest=False).indices
    # Nearest observed depth in a 3x3 neighbourhood. Missing samples block free-space votes.
    depth = data.depth.view(h,120,160)
    nearest = (-F.max_pool2d(-depth,3,1,1)).flatten()
    chunks = []
    offsets = np.r_[0,np.cumsum(counts)]
    assert offsets[-1]==len(g)
    ids = torch.repeat_interleave(torch.arange(h,device=T.device),
                                   torch.from_numpy(counts).to(T.device), output_size=len(g))
    for lo in range(0,h,batch):
        start,stop = offsets[lo],offsets[min(h,lo+batch)]
        source = ids[start:stop]
        center = g[start:stop,:3]
        q = g[start:stop,3:7]
        w,x,y,z = q.unbind(-1)
        normal = torch.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)),1)
        # Project each candidate only once per verification camera.
        v = views[source]
        P = data.T[v]
        direction = center[:,None]-P[...,:3,3]
        cam = (direction[...,None,:]@P[...,:3,:3])[...,0,:]
        pz = cam[...,2].clamp_min(.1)
        xx,yy = (cam[...,:2]/pz[...,None]*data.K.diagonal()[:2]+data.K[:2,2]).round().long().unbind(-1)
        xy = (yy*160+xx).clamp(0,19199)
        pix = v*19200 + xy
        measured = data.depth.flatten()[pix]
        valid = (xx>=0)&(xx<160)&(yy>=0)&(yy<120)&(cam[...,2]>.1)&(measured>=.3)&(measured<=8.)
        tol = (.025+.008*pz.square()).clamp_max(.15)
        residual = ((measured-pz)/tol).abs()
        good = valid*(residual<2.5)*torch.exp(-.5*residual.square())
        empty = valid & (nearest[pix]-pz>1.6*tol)
        facing = ((normal[:,None]*direction).sum(-1)/pz).abs().clamp(0.,1.6)
        factor = (data.K[0,0]/pz).square()*facing
        # Prior angular footprint corresponds to z/f * stride * .66 in the analytic control.
        footprint = g[start:stop,7]/(.66*stride)
        count = (good*factor).sum(-1)*footprint.square()
        same = good.sum(-1)
        trust = (1.+same)/(1.+same+2.*empty.sum(-1))
        chunks.append(torch.stack([count,trust,same,empty.sum(-1),footprint],-1))
    return torch.cat(chunks)


def modify(g, stats, mode, stride):
    field = g.clone()
    if mode in ("half","quarter"):
        field[:,7:10] *= (.5 if mode=="half" else .25)
        return field
    support, trust, _, _, basis = stats.unbind(-1)
    if mode in ("area","both"):
        scale = optical_width(g[:,10],support,stride) * basis
        field[:,7:10] *= (scale/g[:,7])[:,None]
    if mode in ("conf","both"):
        field[:,10] *= trust.clamp_min(.05)
    return field


@torch.inference_mode()
def run(domain,scene,arms=VARIANTS):
    data,info = load(domain,scene)
    for s in (2,3,5,8):
        variants = [a for a in arms if int(a[-1])==s]
        if not variants:
            continue
        base = directory(domain,scene,"solve"+str(s))
        pre, = read(base/"sealed.csv")
        assert pre["map_sha"] == digest(base/"field.npz") and pre["track"]==info["track"]
        g = on_disk(base)
        stages = np.load(base/"commit.npy")
        counts = stages[:,6].astype(np.int64)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        stats = evidence(data,g,counts,s)
        torch.cuda.synchronize()
        shared = time.perf_counter()-start
        assert stats.isfinite().all()
        for arm in variants:
            d = directory(domain,scene,arm)
            if (d/"sealed.csv").is_file():
                prior, = read(d/"sealed.csv")
                assert prior["parent"]==pre["map_sha"] and prior["map_sha"]==digest(d/"field.npz")
                continue
            d.mkdir(exist_ok=True,parents=True)
            output = modify(g,stats,arm[:-1],s)
            assert torch.isfinite(output).all() and (output[:,7:11]>0).all()
            assert torch.equal(g[:,:7],output[:,:7]) and torch.equal(g[:,11:],output[:,11:])
            np.savez(d/"field.npz",g=output.cpu().numpy())
            record = dict(**info,arm=arm,weights="direct",code=digest(Path(__file__)),stride=s,
                          points=len(output),map_bytes=(d/"field.npz").stat().st_size,
                          map_sha=digest(d/"field.npz"),parent=pre["map_sha"],evidence_s=shared,
                          support=float(stats[:,0].mean()),trust=float(stats[:,1].mean()),
                          scale_ratio=float((output[:,7]/g[:,7]).mean()),opacity=float(output[:,10].mean()))
            publish(d,"sealed",[record])
            print(arm,scene,len(output),record["scale_ratio"],record["opacity"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.085)
    run(sys.argv[1],sys.argv[2])
