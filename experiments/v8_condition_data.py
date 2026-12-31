"""Prepare protected fields and writing-camera tensors. No target or query images are loaded."""
import json
import os
import sys
import struct

import numpy as np
import torch

from experiments.v4_queue import ROOT,atomic,run,sha
from experiments.v4_sources import TUM,legacy
from experiments.v4_controls import save
from experiments.v5_packets import inputs
from experiments.v8_clearance import compile_lib
from experiments.v8_data import TRAIN,DIAGNOSTIC,DEV,LAPS
from experiments.v8_extra import SITES,data
from experiments.v8_store import V7,COR,baseline,parts,init
from splatgain.v3x_compact import unpack
from splatgain.v7_stream import checked_stream
from splatgain.v8_condition import condition,reduce_grid

HERE=ROOT/"protected_data"
SCENES=DEV+SITES
KEYS=TRAIN+DIAGNOSTIC+SCENES
assert len(KEYS)==len(set(KEYS))==91


def source(s):
    if s not in KEYS:
        raise ValueError("scene outside the named cohort")
    new,labels=None,None
    if s in TUM:
        from splatgain.v7_service import unpack_stream
        base=ROOT/"complete/0/joint"
        i=TUM.index(s)
        row=json.loads((base/"session.json").read_text())["records"][i]
        folder=base/f"{i:04d}"
        src=folder/"tracker/mav0"
        sensor=np.memmap(src/"coarse.bin",mode="r",offset=16,dtype=[
            ("c","u1",(120,160,3)),("d","<u2",(120,160))])
        assert row["sensor"]==checked_stream(src/"coarse.bin",row["writes"])
        assert row["initial"]==sha(folder/"seed.sg16") and row["camera"]==sha(src/"gt_trajectory.csv")
        _,_,_,t,_=unpack_stream(src)
        g=unpack((folder/"seed.sg16").read_bytes())
        c,z,k=sensor["c"],sensor["d"],(131.25,131.25,79.625,59.625)
    else:
        c,z,k,t,g=data(s) if s in SITES else inputs(V7/"inputs"/s)
        c,z,k=reduce_grid(c,z,k)
        if s in LAPS:
            n=int(s[-1])
            with legacy():
                from experiments.v3j_protocol import keep,lap
            with np.load(COR/"paths"/str(n)/"track.npz",allow_pickle=False)as f:
                ids=f["ids"]
                assert np.array_equal(ids,keep(n)) and all(lap(i)!=n for i in ids)
                sel=ids%32==0
                assert np.allclose(f["poses"][sel],t,atol=1.e-10,rtol=0.)
            names=np.array([lap(i)for i in ids[sel]])
            assert set(names)=={1,2,3}-{n}
            labels=names!=names[0]
            g,new=parts(baseline(n))
    assert len(c)==len(z)==len(t) and len(g)>0
    return g,c,z,k,t,new,labels


def prep(s,write=True):
    init()
    g,c,z,k,t,other,labels=source(s)
    pair,packet=condition(g,c,z,k,t,compile_lib(),new=other,labels=labels)
    first,second=pair
    data=struct.pack("<I",len(first))+first+second
    a,b=parts(data)
    ids=packet["ids"]
    meta=dict(scene=s,frames=len(t),width=z.shape[2],height=z.shape[1],old=len(a),new=len(b),
              groups=len(ids),used_old=int(ids[...,0].unique().numel()),used_new=int(ids[...,1].unique().numel()))
    assert meta["groups"]>0 and meta["groups"]<=8*min(len(t),16)
    assert packet["observed"].shape==(*ids.shape,6)
    if write:
        folder=HERE/s
        folder.mkdir(parents=True,exist_ok=False)
        (folder/"input.bin").write_bytes(data)
        torch.save({k:v.cpu()for k,v in packet.items()},folder/"packet.pt")
        atomic(folder/"ready.json",dict(meta=meta,files={p:sha(folder/p)for p in ("packet.pt","input.bin")}))
    print(meta,flush=True)
    return meta


def verify(s):
    assert s in KEYS
    d=HERE/s
    record=json.loads((d/"ready.json").read_text())
    assert record["meta"]["scene"]==s
    assert record["files"]=={k:sha(d/k)for k in ("packet.pt","input.bin")}
    return record["meta"]


def read_case(s):
    verify(s)
    d=HERE/s
    pair=tuple(torch.as_tensor(v,device="cuda")for v in parts((d/"input.bin").read_bytes()))
    packet=torch.load(d/"packet.pt",map_location="cpu",weights_only=True)
    return pair,{k:v.cuda()for k,v in packet.items()}


def queue():
    tasks={s:(set(),"v8_condition_data",[s],[f"protected_data/{s}/{f}"for f in
            ("input.bin","packet.pt","ready.json")])for s in KEYS}
    run("protected_data",tasks,5)
    save("protected_data",[verify(s)for s in KEYS])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        prep(sys.argv[1])
    else:
        queue()
