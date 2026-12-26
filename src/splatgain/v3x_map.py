"""Standalone late-revision RGB-D Gaussian mapper, using only sensor data and T_wc.

No external reconstruction or reference pose is read. The input camera file
uses the repository's sensor-only CSV schema. Source images are sampled once.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import csv
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .v3.tum import pairs, verify_track, role
from .v3w_dense import pack as observations
from .v3w_field import make
from .v3w_solve import RaySolver
from .v3x_color import refine
from .v3x_compact import pack,unpack


def frames(folder,track,threads=3):
    """Read exactly the non-query, localized writes. Verify every timestamp."""
    folder = Path(folder)
    sequence,_ = pairs(folder)
    with Path(track).open(encoding="utf8") as f:
        poses = verify_track(sequence,list(csv.DictReader(f)))
    accepted = [i for i in sorted(poses) if i%8==0]
    if not accepted or any(role(i,40)!="sensor" for i in accepted):
        raise ValueError("invalid accepted-frame set")
    K = np.array(json.loads(sequence[0][2])["K"],dtype=np.float64)
    def load(i):
        info = json.loads(sequence[i][2])
        rgb = cv2.imread(str(folder/info["rgb"]),cv2.IMREAD_COLOR)
        z = cv2.imread(str(folder/info["depth"]),cv2.IMREAD_UNCHANGED)
        if rgb is None or rgb.shape!=(480,640,3) or z is None or z.shape!=(480,640) or z.dtype!=np.uint16:
            raise ValueError(f"bad RGB-D input at write {i}")
        return rgb[1::4,1::4,::-1].copy(),z[1::4,1::4].copy()
    with ThreadPoolExecutor(threads) as pool:
        rgb,depth = zip(*pool.map(load,accepted),strict=True)
    h = sha256()
    for c,z in zip(rgb,depth,strict=True):
        h.update(c.tobytes()+z.astype("<u2").tobytes())
    K[:2,2] -= 1.
    K[:2] /= 4.
    receipt = dict(sensor=h.hexdigest(),track=sha256(Path(track).read_bytes()).hexdigest(),
                   pairs=len(sequence),planned=len(sequence[::8]),written=len(accepted))
    return (np.stack(depth),np.stack(rgb),np.stack([poses[k] for k in accepted]),K),receipt


def sensors(raw,device="cuda"):
    depth,rgb,T,K = raw
    if not np.isfinite(T).all() or not np.allclose(T[:,3,:],[0,0,0,1]):
        raise ValueError("invalid T_wc")
    R = T[:,:3,:3]
    if not np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=1.e-5) or (np.linalg.det(R)<0.).any():
        raise ValueError("camera is not a proper rigid transform")
    f = lambda x: torch.as_tensor(x,device=device,dtype=torch.float32)
    return observations(f(depth.astype("i4"))/5000.,f(rgb)/255.,f(T),f(K))


def filtration(data,g,counts,stride,views=48,batch=8):
    """Batched optical footprint estimate at fixed candidate locations.

    Project all points of a source block to the same camera list. Broadcasting
    the camera matrices over blocks avoids one 4x4 matrix per point and view.
    """
    T = data.T
    C = T[:,:3,3]
    R = T[:,:3,:3]
    if not (views>0 and batch>0):
        raise ValueError("empty camera budget")
    dist = torch.cdist(C,C)+1.5*(1.-R[:,:,2]@R[:,:,2].T)
    keys = dist.topk(min(len(T),views),largest=False).indices
    nearest = -F.max_pool2d(-data.depth.reshape(-1,120,160),3,1,1).flatten()
    off = np.r_[0,np.cumsum(counts)]
    if off[-1]!=len(g):
        raise ValueError("inconsistent block sizes")
    result = []
    z0 = g[:,7]/(.66*stride)
    for l in range(0,len(T),batch):
        r = min(l+batch,len(T))
        length = int(max(counts[l:r]))
        if not length:
            continue
        seq = torch.arange(length,device=T.device)
        index = torch.tensor(off[l:r,None],device=T.device)+seq
        accepted = index < torch.tensor(off[l+1:r+1,None],device=T.device)
        index = index.clamp_max(len(g)-1)
        point = g[index]
        x = point[:,:,:3]
        w,q,u,v = point[:,:,3:7].unbind(-1)
        normal = torch.stack((2*(q*v+w*u),2*(u*v-w*q),1.-2*(q*q+u*u)),-1)
        view = keys[l:r]
        ray = x[:,None]-C[view][:,:,None]
        p = ray@R[view]
        z = p[...,2].clamp_min(.1)
        uv = (p[...,:2]/z[...,None]*data.K.diagonal()[:2]+data.K[:2,2]).round().long()
        a,b = uv.unbind(-1)
        inside = (a>=0)&(a<160)&(b>=0)&(b<120)&(p[...,2]>.1)
        address = view[:,:,None]*19200+(b*160+a).clamp(0,19199)
        depth = data.depth.flatten()[address]
        valid = inside & (depth>=.3) & (depth<=8.)
        radius = (.025+.008*z.square()).clamp_max(.15)
        gap = (depth-z).abs()/radius
        agree = valid*(gap<2.5)*torch.exp(-.5*gap.square())
        clear = valid & (nearest[address]-z>1.6*radius)
        angle = ((ray*normal[:,None]).sum(-1)/z).abs().clamp(0.,1.6)
        degree = (agree*angle*(data.K[0,0]/z).square()).sum(1)*z0[index].square()
        confidence = (1.+agree.sum(1))/(1.+agree.sum(1)+2.*clear.sum(1))
        result.append(torch.stack([degree,confidence],-1)[accepted])
    density,trust = torch.cat(result).unbind(-1)
    alpha = g[:,10]
    # Series for Li_2, evaluated on positive alpha below one.
    term = alpha
    energy = alpha
    for i in range(2,25):
        term = term*alpha
        energy = energy + term/(i*i)
    footprint = stride*torch.rsqrt(2*torch.pi*density.clamp_min(1.)*energy.clamp_min(.05)/4.)
    width = footprint.clamp(.36,.82*stride)*z0
    return torch.cat(((width/g[:,7])[:,None].expand(-1,3),trust.clamp_min(.05)[:,None]),1)


def materialize(data, stride=3, model=None, updates=3, *, batch=8,views=48,stamp=None):
    """Full mapping including coverage, optional controller, and sensor-colour reassignment."""
    if updates<0:
        raise ValueError("negative update count")
    def mark(name):
        if stamp is not None:
            stamp(name)
    with torch.no_grad():
        direct,log = make(data,None,stride=stride,batch=batch)
        mark("joint")
        count = log[:,6].to(torch.long).cpu().numpy()
        controls = filtration(data,direct,count,stride,views=views,batch=batch)
        mark("coverage")
        if model is None:
            g = direct
        else:
            g,other = make(data,model,stride=stride,batch=batch)
            if not torch.equal(other[:,6],log[:,6]):
                raise ValueError("learned candidate mismatch")
        g[:,7:11] *= controls
        mark("write")
    if updates:
        g,trace = refine(g,data,mode="uniform",steps=updates,robust_scale=None,batch=3)
    else:
        trace = []
    mark("color")
    return g,trace


def code_sha():
    d = Path(__file__).resolve().parent
    names = ("v3x_map.py","v3x_color.py","v3x_compact.py","v3w_dense.py","v3w_field.py","v3w_solve.py")
    return sha256(b"".join((d/f).read_bytes() for f in names)).hexdigest()


def load_model(path):
    model = RaySolver("attention")
    model.load_state_dict(torch.load(path,map_location="cpu",mmap=True,weights_only=True))
    return model.cuda().eval()


def build(folder,track,out,*,stride=3,model=None,updates=3,views=48,batch=8):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ticks = {"start":time.perf_counter()}
    def stamp(name):
        torch.cuda.synchronize()
        ticks[name] = time.perf_counter()
    raw,meta = frames(folder,track)
    stamp("input")
    data = sensors(raw)
    stamp("prepare")
    field,trace = materialize(data,stride,model,updates,batch=batch,views=views,stamp=stamp)
    g = field.cpu().numpy()
    stamp("copy")
    payload = pack(g)
    stamp("encode")
    with out.open("xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    stamp("publish")
    loaded = unpack(out.read_bytes())
    stamp("reopen")
    if loaded.shape!=g.shape or not np.isfinite(loaded).all():
        raise ValueError("bad map")
    keys = list(ticks)
    delta = {k+"_s":ticks[k]-ticks[j] for j,k in zip(keys,keys[1:])}
    return dict(**meta,stride=stride,views=views,updates=updates,attention=int(model is not None),
                weights_bytes=0 if model is None else sum(t.numel()*t.element_size() for t in model.parameters()),
                points=len(g),bytes=len(payload),sha=sha256(payload).hexdigest(),code=code_sha(),
                peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                backend_s=ticks["copy"]-ticks["prepare"],
                map_to_disk_s=ticks["publish"]-ticks["start"],
                verified_s=ticks["reopen"]-ticks["start"],**delta)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--track",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--stride",type=int,default=3)
    p.add_argument("--updates",type=int,default=3)
    p.add_argument("--views",type=int,default=48)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net = load_model(args.weights) if args.weights else None
    result = build(args.input,args.track,args.output,stride=args.stride,model=net,updates=args.updates,views=args.views)
    print(json.dumps(result))


if __name__=="__main__":
    main()
