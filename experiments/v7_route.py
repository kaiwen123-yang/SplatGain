"""Sensor-only real panel to test the object-trained optical model on robot and public streams."""
import os
import sys
import json
import numpy as np
import torch
from experiments.v7_map import ROOT,setup,source,TUM,run,emit,read,sha,atomic,MODES,DEVICES,PRIVATE
from experiments.v7_peel import initial
from experiments.v7_flow import load
from experiments.v7_fast import read_stream
from experiments.v5_summary import verify_group
from splatgain.v5_wire import decode
from splatgain.v7_route import regions,expand

STORE=ROOT/"route"


def sensors(s,m):
    c,z,k,T,_=source(s,m)
    if s in TUM:
        _,_,_,poses,links=read_stream(ROOT/"sprint/0/links"/s/"tracker/mav0")
        if m=="direct":
            assert np.allclose(poses,T)
    else:
        links=load(s,"full")
    raw,h=initial(s,m)
    g=torch.tensor(decode(raw),device="cuda")
    return c,z,k,T,g,links,h


@torch.inference_mode()
def generate(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.235)
    folder=STORE/m/s
    folder.mkdir(exist_ok=True,parents=True)
    c,z,k,T,g,e,h=sensors(s,m)
    count=40 if len(c)<=36 else 8
    cap=6800 if count==40 else 1200
    field,pack,criteria,sizes=regions(c,z,k,T,g,e,tiles=count,cap=cap)
    assert torch.isfinite(field).all()and all(v.isfinite().all()for v in pack.values())
    assert "teacher"not in pack and "target"not in pack
    file=folder/"packet.pt"
    torch.save((field.cpu(),{k:v.cpu()for k,v in pack.items()},tuple(v.cpu()for v in criteria)),file.with_suffix(".part"))
    file.with_suffix(".part").replace(file)
    record=dict(scene=s,mode=m,writes=len(T),initial=h,base=sizes[0],front=sizes[1],rear=sizes[2],holes=sizes[3],
           samples=len(criteria[0]),windows=count,points=len(field),packet=sha(file),peak=torch.cuda.max_memory_allocated())
    atomic(folder/"seal.json",record)
    print(s,m,len(T),len(field),len(criteria[0]),record["peak"])


def restore(s,m):
    folder=STORE/m/s
    record=json.loads((folder/"seal.json").read_text())
    assert sha(folder/"packet.pt")==record["packet"]
    c,z,k,T,g,e,h=sensors(s,m)
    assert h==record["initial"] and len(T)==record["writes"]
    field,pack,conditions=torch.load(folder/"packet.pt",map_location="cuda",weights_only=True)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    assert torch.equal(field[:len(g)],g)
    return g,field,pack,expand(conditions,d),rgb,d,k,T


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        generate(*sys.argv[1:])
    else:
        verify_group(ROOT,"products",76)
        tasks={f"{m}_{s}":(set(),"v7_route",[s,m],[f"route/{m}/{s}/seal.json",f"route/{m}/{s}/packet.pt"])
               for s in DEVICES for m in MODES}
        run("route",tasks,2)
        emit.save("route",[json.loads((STORE/m/s/"seal.json").read_text())for m in MODES for s in DEVICES if s not in PRIVATE])
