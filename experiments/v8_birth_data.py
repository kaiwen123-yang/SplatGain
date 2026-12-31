"""Separate an older camera set from the set that will receive pose and surface edits."""
import os
import sys
import torch
import numpy as np
from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read
from experiments.v8_store import init,gpu
from experiments.v8_condition_data import SCENES,TRAIN,DIAGNOSTIC,source
from experiments.v8_prospective import SCENES as RESERVED
from splatgain.v8_birth import paired

KEYS=TRAIN+DIAGNOSTIC+SCENES
assert not set(KEYS).intersection(RESERVED)and len(KEYS)==91
HOME=ROOT/"birth_data"


def host(obj):
    if isinstance(obj,dict):
        return {k:host(v)for k,v in obj.items()}
    if isinstance(obj,tuple):
        return tuple(host(v)for v in obj)
    return obj.detach().cpu()


def device(obj):
    if isinstance(obj,dict):
        return {k:device(v)for k,v in obj.items()}
    if isinstance(obj,tuple):
        return tuple(device(v)for v in obj)
    return obj.cuda()


def make(s,publish=True):
    assert s in KEYS
    init()
    _,c,z,k,t,_,tag=source(s)
    if tag is None:
        tag=np.arange(len(t))%2
    groups=gpu(tag,torch.long)
    mm=gpu(np.rint(z.astype("f")*.2),torch.int32)
    c=gpu(c,torch.uint8)
    samples=paired(gpu(t),k,mm,c,groups,1921+KEYS.index(s))
    records=[]
    for mode,v in zip(("natural","offset"),samples,strict=True):
        p=v["packet"]
        records.append(dict(scene=s,mode=mode,source=len(t),live=len(v["pose"]),
                    active=len(p["camera"]),groups=len(p["x"]),rays=p["x"].shape[1],
                    old=len(v["a"]),new=len(v["b"]),
                    old_active=int(p["ids"][...,0].unique().numel()),
                    new_active=int(p["ids"][...,1].unique().numel())))
        print(records[-1],flush=True)
    if publish:
        home=HOME/s
        home.mkdir(parents=True,exist_ok=False)
        torch.save(host(samples),home/"views.pt")
        save("birth_data_"+s,records)
    return samples


def fetch(s):
    assert s in KEYS
    import json
    name=f"birth_data/{s}/views.pt"
    d=json.loads((ROOT/f"receipts/birth_data_{s}.json").read_text())
    assert d["exit"]==0 and d["outputs"][name]==sha(ROOT/name)
    return device(torch.load(ROOT/name,weights_only=True,map_location="cpu"))


def queue():
    tasks={s:(set(),"v8_birth_data",[s],[f"birth_data/{s}/views.pt",f"results/birth_data_{s}.csv"])for s in KEYS}
    run("birth_data",tasks,6)
    save("birth_data",[r for s in KEYS for r in read(ROOT/f"results/birth_data_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        make(*sys.argv[1:])
    else:
        queue()
