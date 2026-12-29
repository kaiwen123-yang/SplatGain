"""Add four RGB alternative witnesses to the exact same source tiles as the ownership fit."""
import json
import os
import sys
from functools import lru_cache
import torch
from experiments.v7_map import ROOT,setup,run,emit,atomic,sha
from experiments.v7_windows import HERE,DEST,NAMES,source,sealed,data,modify,dump,split,files,block as original
from experiments.v5_summary import verify_group
from splatgain.v7_radiometry import build

STORE=HERE/"radiometry"
ITEMS=NAMES+tuple((s,"real")for s in data.AVAILABLE)
KEYS=("evidence_rgb","J_rgb","A_rgb","B_rgb","res_rgb","old_rgb","stereo","mutual")


@torch.inference_mode()
def generate(s,v):
    assert (s,v)in ITEMS
    c,z,k,T,_=source(s)
    current=torch.load(sealed(s,"field.pt"),weights_only=True,map_location="cuda")
    U,g,_=modify(s,v,T,current)
    saved,_=files(s,v,False)
    b={name:saved[name].transpose(0,1).flatten(1,2).contiguous().cuda()for name in
       ("px","id","match","depth","proposal")}
    b.update(depth=b["depth"].float(),proposal=b["proposal"].float())
    assert int(b["id"].max())<len(g)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    x=build(rgb,d,k,U,g,b)
    target=STORE/s/v
    target.mkdir(exist_ok=True,parents=True)
    file=dump(target/"rgb.pt",split(x))
    active=x["evidence_rgb"][...,15]>0
    count=active.sum((0,1,2)).tolist()
    record=dict(scene=s,variant=v,views=len(z),tokens=b["px"].numel(),mutual=int(x["mutual"].sum()),
          front=count[0],previous=count[1],rear=count[2],visible=count[3],
          source=sha(DEST/s/v/"observed.pt"),appearance=file)
    atomic(target/"seal.json",record)
    print(s,v,count,record["mutual"])


@lru_cache(maxsize=96)
def additional(s,v):
    p=STORE/s/v
    record=json.loads((p/"seal.json").read_text())
    assert sha(p/"rgb.pt")==record["appearance"]
    assert json.loads((DEST/s/v/"seal.json").read_text())["observed"]==record["source"]
    values=torch.load(p/"rgb.pt",weights_only=True,map_location="cpu",mmap=True)
    assert set(values)==set(KEYS)
    return values


def block(s,v,i,training=False):
    b,y=original(s,v,i,training)
    rgb=additional(s,v)
    for name,t in rgb.items():
        x=t[i].to(device="cuda",non_blocking=True)
        b[name]=x.float()if x.dtype==torch.float16 else x
    return b,y


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        setup()
        torch.cuda.set_per_process_memory_fraction(.1)
        for s,v in ITEMS[int(sys.argv[1])::4]:
            generate(s,v)
    else:
        for split_name in ("train","held"):
            verify_group(ROOT,"windows_"+split_name,6)
        tasks={str(j):(set(),"v7_radiometry",[str(j)],
                [f"object_study/radiometry/{s}/{v}/seal.json"for s,v in ITEMS[j::4]])for j in range(4)}
        run("radiometry",tasks,2)
        emit.save("radiometry",[json.loads((STORE/s/v/"seal.json").read_text())for s,v in ITEMS])
