"""Candidate replay without reference labels, on matched original and extra single-fault samples."""
import json
import os
import sys
import cv2
import numpy as np
import torch
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v7_map import setup,emit,PRIVATE,BANK,read
from experiments.v5_data import CASES
from experiments.v7_anchor import load as anchor_load
from experiments import v7_register as registration,v7_data as data
from splatgain.v7_alternatives import tables

HOME=ROOT/"actions"
SINGLE=("camera","surface","missing")
PLAN=data.plan()+[(s,"direct",v)for s in CASES for v in SINGLE]


def create(s,m,v):
    if s in CASES and v in SINGLE:
        data.prepare(s,m,v)
        registration.generate(s,m,v)
    b,sup=anchor_load(s,m,v)
    if s in CASES:
        k,h,w=[525.,525.,319.5,239.5],480,640
    else:
        import struct
        with (BANK/s/"fine.bin").open("rb")as f:
            w,h,*k=struct.unpack("<II4f",f.read(24))
    response=tables(b,k,h,w)
    assert response.shape==(*b["id"].shape,6,20)
    d=HOME/m/v/s
    d.mkdir(exist_ok=True,parents=True)
    f=d/"response.pt"
    torch.save(response.half().cpu(),f.with_suffix(".part"))
    f.with_suffix(".part").replace(f)
    init=sha(data.location(s,m,v)/"seal.json")
    colors=sha(registration.DEST/m/v/s/"seal.json")
    flags=[int((sup["y"]==i).sum())for i in range(4)]if sup else [0]*4
    rec=dict(scene=s,start=m,variant=v,source=init,cameras=colors,file=sha(f),
            legal=int(b["legal"].sum()),**dict(zip(("unchanged","camera","surface","missing"),flags)))
    atomic(d/"seal.json",rec)
    print(s,m,v)


def load(s,m="direct",mode="real",training=False):
    b,sup=anchor_load(s,m,mode,training)
    d=HOME/m/mode/s
    f=d/"response.pt"
    rec=json.loads((d/"seal.json").read_text())
    assert sha(data.location(s,m,mode)/"seal.json")==rec["source"]
    assert sha(registration.DEST/m/mode/s/"seal.json")==rec["cameras"] and sha(f)==rec["file"]
    b["alternatives"]=torch.load(f,weights_only=True,map_location="cuda").float()
    return b,sup


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        setup()
        cv2.setNumThreads(1)
        torch.cuda.set_per_process_memory_fraction(.14)
        for job in PLAN[int(sys.argv[1])::6]:
            create(*job)
    else:
        jobs={str(j):(set(),"v7_optdata",[str(j)],[f"actions/{m}/{v}/{s}/seal.json"for s,m,v in PLAN[j::6]])for j in range(6)}
        run("opticaldata",jobs,6)
        rows=[json.loads((HOME/m/v/s/"seal.json").read_text())for s,m,v in PLAN if s not in PRIVATE]
        emit.save("actions",rows)
