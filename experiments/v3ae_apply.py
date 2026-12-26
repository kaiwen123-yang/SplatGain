"""Run a fixed analytic panel. Never open the query stream before all candidate files exist."""
from pathlib import Path
import sys
import time
import cv2
import torch
import numpy as np

from experiments.v3ae_scene import (ANALYTIC,WORK,PUB,DEV,construct,load,analytical,close,read,publish,digest)
import gsplat
from experiments.v3w_quality import planes


def compare_camera(src):
    # The custom opacity differential uses a finite support, conditional on a fixed splat order.
    # Check its zero-step output against the independent reader before using its gradients.
    maximum = []
    cloud = planes(src.field)
    K = src.data.K.clone()
    K[:2,2] += .5
    for i in range(len(src.data.T)):
        image,alpha,_ = gsplat.rasterization(*cloud[:5],src.data.inv[i:i+1].contiguous(),
                   K[None],160,120,packed=False,eps2d=.09/16.,near_plane=.05,
                   render_mode="RGB+ED",backgrounds=K.new_full((1,3),.05))
        rgb,z,a = image[0,:,:,:3],image[0,:,:,3],alpha[0,:,:,0]
        q = src.initial[i]
        expected = torch.cat([rgb.reshape(120,160,3),(a.reshape(120,160)*(z.reshape(120,160)-src.data.depth[i].reshape(120,160)))[...,None],(1.-a.reshape(120,160))[...,None]],2)
        err = (q-expected).abs().flatten(0,1)
        maximum.append(torch.stack([err.mean(0),err.amax(0)]))
    diff = torch.stack(maximum)
    return dict(avg_rgb=float(diff[:,0,:3].mean()),avg_depth_moment=float(diff[:,0,3].mean()),
               avg_trans=float(diff[:,0,4].mean()),max_rgb=float(diff[:,1,:3].max()),
               max_depth_moment=float(diff[:,1,3].max()),max_trans=float(diff[:,1,4].max()))


def run(s):
    assert s in DEV
    data,meta = load("smooth",s)
    d = WORK/"analytic"/s
    d.mkdir(exist_ok=True,parents=True)
    torch.cuda.synchronize()
    start = time.monotonic()
    src = construct(data)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    q = compare_camera(src)
    p = src.factors
    example = dict(**meta,factor_s=elapsed,**q,
               coupling=float(p.U.norm()),positive_diag=int((p.D>0.).sum()),
               gpu_peak_allocated=torch.cuda.max_memory_allocated())
    publish(d,"agreement",[example])
    print("preflight",example,flush=True)
    if max(q["avg_rgb"],q["avg_depth_moment"],q["avg_trans"])>1.e-3:
        raise RuntimeError("reference raster mismatch")
    gathered = []
    for a in ANALYTIC:
        x,u,objective = analytical(src,a)
        rec = close(src,x,u,d/a,meta,a,loss=objective)
        gathered.append(rec)
    assert len({r["slots_sha"] for r in gathered})==len({r["base_sha"] for r in gathered})==1
    assert len({r["bytes"] for r in gathered})==1
    publish(d,"records",gathered)
    print("closed",s,len(gathered),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.09)
    run(sys.argv[1])
