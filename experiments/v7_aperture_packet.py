"""Build registration packets from sealed sensor-only maps. Excludes the preregistered eleven objects."""
import os
import sys
import json
import torch
from experiments.v7_map import ROOT,setup,run,sha,atomic,emit,read
from experiments.v7_virtual_map import SCENES,VALID,inputs
from experiments.v7_scanbank import evidence
from experiments.v7_windows import dump
from experiments.v5_summary import verify_group
from splatgain.v5_wire import decode
from splatgain.v7_aperture import observe,coefficients
from splatgain.v7_fused import observe as layers
from splatgain.v7_virtual import intermediate

OBJECTS=(*SCENES,*VALID)
DEST=ROOT/"registration_inputs"
SOURCES=("write","middle")


def sensors(s):
    if s not in OBJECTS:
        raise ValueError("expected a development object")
    c,z,k,T,_,base,raw=inputs(s)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    g=torch.tensor(decode(raw),device="cuda")
    return d,rgb,k,T,g,base,raw


def capture(d,rgb,ev,k,T,Q,g,omit=True):
    rays=observe(d,rgb,ev,k,T,Q,omit)
    optical=coefficients(g,k,Q,d.shape[-2:],rays["px"],rays["levels"],addresses=True)
    return dict(**rays,**optical)


@torch.inference_mode()
def record(s):
    import hashlib
    setup()
    torch.cuda.set_per_process_memory_fraction(.062)
    d,rgb,k,T,g,base,raw=sensors(s)
    if s in VALID:
        ev=evidence(s)[0].contiguous()
    else:
        start=torch.tensor(decode(base),device=d.device)
        ev=layers(rgb,d,k,T,start,compact=True)[0]
    folder=DEST/s
    folder.mkdir(exist_ok=True,parents=True)
    rows=[]
    for group in SOURCES:
        direct=group=="write"
        Q=T if direct else intermediate(T)
        b=capture(d,rgb,ev,k,T,Q,g,direct)
        path=folder/(group+".pt")
        h=dump(path,b)
        p=b["levels"]
        active=(p[...,2]>.25)&(p[...,5]>p[...,2]+.1)
        assert b["addresses"].max()<len(g)
        rows.append(dict(scene=s,group=group,views=len(Q),sites=b["px"].numel(),pair=int(active.sum()),
                  overflow=int((~b["trust"]).sum()),size=path.stat().st_size,points=len(g),
                  field=hashlib.sha256(raw).hexdigest(),packet=h))
        print(rows[-1],flush=True)
        del b
    atomic(folder/"seal.json",rows)


def packet(s,group):
    if s not in OBJECTS or group not in SOURCES:
        raise ValueError("out of scope")
    folder=DEST/s
    row,=[r for r in json.loads((folder/"seal.json").read_text())if r["group"]==group]
    path=folder/(group+".pt")
    assert sha(path)==row["packet"]
    return torch.load(path,weights_only=True,map_location="cuda")


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        record(sys.argv[1])
    else:
        verify_group(ROOT,"aperture_data",24)
        verify_group(ROOT,"virtual_map",8)
        tasks={s:(set(),"v7_aperture_packet",[s],[f"registration_inputs/{s}/seal.json"])for s in OBJECTS}
        run("registration_inputs",tasks,2)
        emit.save("registration_inputs",[q for s in OBJECTS for q in json.loads((DEST/s/"seal.json").read_text())])
