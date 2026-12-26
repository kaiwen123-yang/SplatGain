"""Seal solver-conditioned fields with identical admission and exposure inputs."""
from hashlib import sha256
from pathlib import Path
import sys
import os
import time
import cv2
import numpy as np
import torch

from experiments.v3w_data import (PUB, BASE, DOMAIN, EXTRA, SCENES, digest, read, publish,
                                  directory, on_disk, load)
from experiments.v3w_learn import KINDS, SEEDS, STRIDE, exposure, restore, change_scale
from splatgain.v3w_field import admission, make

ALL = ("direct", *(f"{a}_{k}" for k in SEEDS for a in KINDS))
INTERVENTIONS = ("geometry_11","appearance_11","no_update_11","fixed_camera_11")


def coverage(root, *, stride=STRIDE, batch=6):
    T = root.T
    dist = torch.cdist(T[:,:3,3],T[:,:3,3]) + 1.5*(1.-T[:,:3,2]@T[:,:3,2].T)
    keys = dist.argsort(dim=1,stable=True)[:,:min(len(T),48)]
    scale, ids = [], []
    for t in range(0,len(T),batch):
        ii = torch.arange(t,min(t+batch,len(T)),device=T.device)
        index, ok = admission(ii,stride)
        used = ok & torch.gather(root.valid[ii],1,index)
        factor,_,_ = exposure(root,ii,keys[ii],stride=stride)
        scale.append(factor[used])
        ids.append((index+ii[:,None]*19200)[used])
    return torch.cat(scale),torch.cat(ids)


@torch.inference_mode()
def construct(sensors,model,scale,*,stride=STRIDE,feedback=True,camera=True,batch=6):
    g,stats = make(sensors,model,stride=stride,feedback=feedback,camera=camera,batch=batch)
    if len(g)!=len(scale):
        raise ValueError("different population")
    return change_scale(g,scale),stats


def write(g,info,arm,attrs):
    d = directory(info["domain"],info["scene"],arm)
    d.mkdir(parents=True,exist_ok=True)
    if not (torch.isfinite(g).all() and (g[:,7:11]>0).all() and (g[:,10]<1.).all()):
        raise ValueError("invalid field")
    if not ((g[:,11:]>=-1.e-6)&(g[:,11:]<=1.+1.e-6)).all():
        raise ValueError("invalid color")
    name = d/"field.npz"
    with (d/"field.partial").open("wb") as f:
        np.savez(f,g=g.cpu().numpy())
    os.replace(d/"field.partial",name)
    assert torch.equal(on_disk(d),g)
    row = dict(**info,arm=arm,points=len(g),map_bytes=name.stat().st_size,map_sha=digest(name),**attrs)
    publish(d,"sealed",[row])
    return row


@torch.inference_mode()
def deploy(domain,s,models=ALL,*,stride=STRIDE,tag=""):
    root, info = load(domain,s)
    torch.cuda.synchronize()
    tick = time.monotonic()
    scale, ids = coverage(root,stride=stride)
    torch.cuda.synchronize()
    cost = time.monotonic()-tick
    address = sha256(ids.cpu().numpy().tobytes()).hexdigest()
    density = sha256(scale.cpu().numpy().tobytes()).hexdigest()
    for group in models:
        arm = tag+group
        dst = directory(domain,s,arm)
        if group=="direct":
            model, weights = None, "direct"
        else:
            name,k = group.rsplit("_",1)
            kind = name if name in KINDS else "attention"
            model, checkpoint = restore(kind,int(k))
            weights = checkpoint["filesha"]
        if (dst/"sealed.csv").is_file():
            hdr, = read(dst/"sealed.csv")
            assert hdr["weights"]==weights and hdr["track"]==info["track"] and hdr["address"]==address
            assert hdr["map_sha"]==digest(dst/"field.npz") and len(scale)==int(hdr["points"])
            continue
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        g,stats = construct(root,model,scale,stride=stride,feedback=group!="no_update_11",
                            camera=group!="fixed_camera_11")
        torch.cuda.synchronize()
        update = time.perf_counter()-start
        if group in ("geometry_11","appearance_11"):
            base = on_disk(directory(domain,s,tag+"direct"))
            # Separate centres and normal edits from learned colour, width and opacity.
            p,q = (g,base) if group=="geometry_11" else (base,g)
            g = torch.cat([p[:,:7],q[:,7:]],1)
        attrs = dict(weights=weights,address=address,density=density,stride=stride,
                     code=digest(Path(__file__)),coverage_s=cost,update_s=update,
                     peak_bytes=torch.cuda.max_memory_allocated(),
                     shift_mm=float(stats[:,:3].norm(dim=1).mean())*1000,
                     rot_deg=float(torch.rad2deg(stats[:,3:6].norm(dim=1)).mean()))
        row = write(g,info,arm,attrs)
        print(s,arm,len(g),round(cost,4),round(update,4),row["shift_mm"],flush=True)
        del model,g


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.082)
    domain,s = sys.argv[1:3]
    arms = sys.argv[3:] or (*ALL,*INTERVENTIONS)
    deploy(domain,s,arms)
