"""Build native two-layer maps from known ICL-NUIM inputs and estimated camera corrections."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
import torch

from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_native import verify
from experiments.v8_icl_data import ALL,key,get,SMALL,HOME
from experiments.v8_icl_fields import NETS,trajectory
from experiments.v8_reflow import write_cameras,input_folder,reconstruct
from experiments.v8_store import store,init
from splatgain.v8_deploy import load

DEST=HOME/"dense"
CHOICES=("separate","direct","direct_checked","geometry","photometric","wrong","muted","nobias","prior",
         "checked_joint_11","checked_unpaired_11",*(f"full_{k}_{n}" for k,n in NETS))
SUBSET=("separate","direct","full_joint_11","full_unpaired_11")
ARMS=CHOICES+tuple("base__"+name for name in SUBSET)
assert len(ARMS)==len(set(ARMS))==30


@torch.inference_mode()
def build(args):
    assert args in ALL
    init()
    verify()
    label=key(*args)
    t,c,z=get(*args,packet=False)
    proposals=trajectory(args)
    assert np.array_equal(t[1::2],proposals["separate"])
    material,=read(ROOT/"results/protected_inference.csv")
    model=load("odds",ROOT/"release"/material["file"],material["sha256"])
    ledger=[]
    records=[]
    destination=DEST/label
    destination.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(dir=ROOT/"tmp",prefix="reflow-") as temp:
        path=Path(temp)
        stream=input_folder(path,c,z)
        for tag in ARMS:
            camera=tag.removeprefix("base__")
            schedule=t.copy()
            schedule[1::2]=proposals[camera]
            assert np.array_equal(schedule[::2],t[::2])
            write_cameras(stream,schedule)
            raw,meta=reconstruct(path,stream,SMALL,model if tag==camera else None)
            size=148+20*(meta["total_old"]+meta["total_new"])
            ledger.append(store(destination,tag,raw,size))
            records.append(dict(scene=label,arm=tag,writes=len(t),groups=meta["groups"],
                           old=meta["total_old"],new=meta["total_new"],size=size,max_error=meta["max_error"]))
            assert meta["frames"]==len(t)
            print(label,tag,size,flush=True)
    atomic(destination/"sealed.json",ledger)
    save("icl_dense_"+label,records)


def queue():
    assert (ROOT/"receipts/icl_fields.exit").read_text().strip()=="0"
    jobs={}
    for args in ALL:
        label=key(*args)
        outputs=[f"icl/dense/{label}/{f}"for f in ("sealed.json",*(k+".bin"for k in ARMS))]
        jobs[label]=(set(),"v8_icl_dense",list(args),outputs+[f"results/icl_dense_{label}.csv"])
    run("icl_dense",jobs,3)
    save("icl_dense",[v for args in ALL for v in read(ROOT/("results/icl_dense_"+key(*args)+".csv"))])


if __name__=="__main__":
    os.umask(0o077)
    build(tuple(sys.argv[1:]))if sys.argv[1:]else queue()
