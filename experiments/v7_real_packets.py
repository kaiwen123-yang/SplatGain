"""Selected exposure packets for L and M on the same original revisit trajectories."""
import sys
import os
import json
import numpy as np
import torch
import cv2
from experiments.v7_map import ROOT,sha,setup,source,run,atomic,MODES,PRIVATE,emit
from experiments.v7_aperture_packet import capture
from experiments.v7_revisit import inputs
from experiments.v7_visits import split
from experiments.v7_flow import edges
from experiments.v7_partition import PROBES
from experiments.v7_windows import dump
from experiments.v5_summary import verify_group
from splatgain.v7_observed_pose import registration,relative_prior
from splatgain.v7_fused import observe
from splatgain.v5_wire import decode

HERE=ROOT/"real_apertures"
STAGE="real_apertures"


def selection(group):
    slots=[]
    for j in (0,1):
        idx=np.flatnonzero(group==j)
        assert len(idx)>=9
        position=np.linspace(0,len(idx)-1,9).round().astype(int)
        slots.extend(idx[position])
    order=np.sort(np.array(slots))
    assert len(np.unique(order))==18
    return order


def aligned(s,m):
    if s not in PROBES or m not in MODES:
        raise ValueError("original development data only")
    rgb,z,k,T,points=source(s,m)
    fold=split(s,len(T))
    ids=selection(fold)
    first,upper,protected,start,revision=inputs(s,m,len(points))
    return rgb[ids],z[ids],k,T[ids],first,upper,protected,fold[ids],len(T)


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.092)
    cv2.setNumThreads(1)
    c,z,k,T,raw,upper,protected,fold,total=aligned(s,m)
    folder=HERE/m/s
    folder.mkdir(parents=True,exist_ok=True)
    old=torch.tensor(decode(raw),device="cuda")
    d=torch.tensor(z.astype("f")/5000.,device=old.device)
    rgb=torch.tensor(c,device=d.device).contiguous()
    obs,_=observe(rgb,d,k,T,old,compact=True)
    x=capture(d,rgb,obs,k,T,T,old)
    fresh=registration(old,k,T,d,rgb,x["px"],x["levels"])
    links=edges(c,z,k)
    fresh["links"]=d.new_tensor(relative_prior(T,links))
    packet=dump(folder/"sensor.pt",dict(**x,**fresh))
    r=dict(scene=s,mode=m,writes=total,selected=len(T),first=int((fold==0).sum()),second=int((fold==1).sum()),
              slots=len(old),samples=x["px"].numel(),trusted=int(x["trust"].sum()),pairs=len(links),sensor=packet,
              peak=torch.cuda.max_memory_allocated())
    atomic(folder/"seal.json",r)
    print(s,m,total,len(T),r["peak"])


def load(s,m):
    f=HERE/m/s
    r=json.loads((f/"seal.json").read_text())
    assert sha(f/"sensor.pt")==r["sensor"]
    b=torch.load(f/"sensor.pt",map_location="cuda",weights_only=True)
    return b,r


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        build(*sys.argv[1:])
    else:
        verify_group(ROOT,"compensation",36)
        jobs={m+"_"+s:(set(),"v7_real_packets",[s,m],[f"real_apertures/{m}/{s}/seal.json"])for s in PROBES for m in MODES}
        run(STAGE,jobs,2)
        emit.save(STAGE,[json.loads((HERE/m/s/"seal.json").read_text())for m in MODES for s in PROBES if s not in PRIVATE])
