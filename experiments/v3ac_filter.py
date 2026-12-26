"""Time-ordered negative evidence, tested on a delivered field. Inputs are write frames only."""
from pathlib import Path
from hashlib import sha256
import json
import time
import sys

import torch
import numpy as np
import cv2

from experiments.v3w_data import BASE,load,publish,read,digest
from experiments.v3z_protocol import DEV
from splatgain.v3w_field import admission
from splatgain.v3z_guard import evidence
from splatgain.v3ac_support import feasible,pyramid,enclosure,observe,fade,unpack

STAGE = BASE/"rebut"
PUB = Path(__file__).resolve().parents[1]/"results/v3ac"
TAGS = ("nominal","fixed","pose","ball")
ARMS = ("base",*TAGS,"matched")


def origins(data,stride):
    order = torch.arange(len(data.T),device=data.T.device)
    index,mask = admission(order,stride)
    counts = (mask & data.valid.gather(1,index)).sum(1)
    return counts.cpu().tolist()


def step(p,width,E,K,planes):
    z = p[:,2]
    uv = (p[:,:2]/z[:,None].clamp_min(.1))*K.diagonal()[:2]+K[:2,2]
    x,y = uv.round().long().unbind(1)
    h,w = planes.shape[1:]
    inside = (z>.10)&(x>=0)&(x<w)&(y>=0)&(y<h)
    xp,yp = x.clamp(0,w-1),y.clamp(0,h-1)
    d = planes[0,yp,xp]
    tol = (.025+.008*z.square()).clamp_max(.15)
    margin = 1.6*tol
    agrees = inside&(d>0.)&((d-z).abs()<=tol)
    nominal = inside&(d>z+margin)
    fixed = (x>0)&(y>0)&(x<w-1)&(y<h-1)&nominal&(planes[1,yp,xp]>z+margin)
    center,ball = enclosure(p,K,E,[0.,.5*width])
    a,supported,_ = observe(planes,*center,margin)
    b,complete,_ = observe(planes,*ball,margin)
    return agrees,torch.stack([nominal,fixed,a,b]),torch.stack([inside,supported,complete])


def accumulate(start,last,num,vote,note,i):
    """Positive support starts a fresh history. A single contradiction cannot suffice."""
    sentinel = start.new_full((),2**30)
    first = torch.where(note,sentinel,torch.where(vote,torch.minimum(start,start.new_tensor(i)),start))
    latest = torch.where(note,-1,torch.where(vote,i,last))
    count = torch.where(note,0,num+vote)
    return first,latest,count


@torch.no_grad()
def decisions(data,array,stride=4):
    device = data.T.device
    field = torch.as_tensor(array,device=device).double()
    n = len(field)
    counts = origins(data,stride)
    if sum(counts)!=n:
        raise ValueError("delivery and chronology do not match")
    size = (len(TAGS),n)
    start = torch.full(size,2**30,device=device,dtype=torch.int32)
    last = torch.full_like(start,-1)
    num = torch.zeros_like(start)
    telemetry = torch.zeros(7,dtype=torch.long,device=device)
    prev = 0
    for i in range(1,len(data.T)):
        prev += counts[i-1]
        if not prev:
            continue
        S,t = evidence(data,i)
        E = feasible(S[0],t[0])
        T = data.T[i].double()
        planes = pyramid(data.depth[i].reshape(120,160))
        for j in range(0,prev,48000):
            part = slice(j,min(prev,j+48000))
            g = field[part]
            p = (g[:,:3]-T[:3,3])@T[:3,:3]
            confirm,votes,visible = step(p,g[:,7:10].amax(1),E,data.K.double(),planes)
            key = (slice(None),part)
            start[key],last[key],num[key] = accumulate(start[key],last[key],num[key],votes,confirm,i)
            telemetry[:3] += visible.sum(1)
            telemetry[3:] += votes.sum(1)
    permitted = (last-start>=3)&(num>=2)&(field[:,10]>0.)[None]
    masks = {k:v for k,v in zip(TAGS,permitted.cpu().numpy(),strict=True)}
    if (masks["ball"]&~masks["pose"]).any() or (masks["pose"]&~masks["nominal"]).any():
        raise RuntimeError("violation of nested camera support")
    ids = np.flatnonzero(masks["nominal"])
    strength = num[0].cpu().numpy()
    chosen = ids[np.argsort(-strength[ids],kind="stable")[:masks["ball"].sum()]]
    masks["matched"] = np.zeros(n,dtype=bool)
    masks["matched"][chosen] = True
    assert masks["matched"].sum()==masks["ball"].sum()
    counts = dict(zip(("projected","center_seen","ball_seen","nominal_free","fixed_free","pose_free","ball_free"),
                      telemetry.cpu().tolist(),strict=True))
    return masks,counts


def original(s):
    path = BASE/"native/repeated/r0"/s/"native4once"
    info = json.loads((path/"clock.json").read_text())
    field = path/"field.sg16"
    assert info["map_id"]==digest(field) and info["arm"]=="native4once"
    assert info["native_build"]==digest(BASE/"native/sgmap")
    return field,info


def seal(data,src,meta,dest):
    dest.mkdir(parents=True,exist_ok=True)
    packet = src.read_bytes()
    array = unpack(packet)
    torch.cuda.synchronize()
    start = time.monotonic()
    masks,metrics = decisions(data,array)
    torch.cuda.synchronize()
    runtime = time.monotonic()-start
    print("decisions",meta["scene"],runtime,metrics,flush=True)
    rows = []
    masks["base"] = np.zeros(len(array),bool)
    for key in ARMS:
        d = dest/key
        d.mkdir(exist_ok=True)
        chosen = masks[key]
        output = src
        new = packet if key=="base" else fade(packet,chosen)
        if key!="base":
            output = d/"field.sg16"
            if not output.exists():
                tmp = output.with_suffix(".tmp")
                tmp.write_bytes(new)
                tmp.replace(output)
        assert output.read_bytes()==new
        r = dict(**meta,arm=key,parent=digest(src),map_id=digest(output),points=len(array),bytes=len(new),
                 selected=int(chosen.sum()),changed_mask=sha256(np.packbits(chosen).tobytes()).hexdigest(),
                 alpha_removed=float(array[chosen,10].astype("d").sum()),measurement_s=runtime,**metrics)
        rows.append(r)
        print(key,r["selected"],flush=True)
    publish(dest,"receipt",rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.05)
    s = sys.argv[1]
    assert s in DEV
    data,meta = load("smooth",s)
    src,r = original(s)
    assert all(meta[k]==r[k] for k in ("sensor","track","writes"))
    seal(data,src,meta,STAGE/"tum"/s)
