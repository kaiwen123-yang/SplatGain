"""Export only learned float arrays. Check tensor identity, source schedule and archive contents."""
import json
import os
import zipfile
import numpy as np
import torch
from experiments.v4_queue import ROOT,sha
from experiments.v4_sources import read
from experiments.v5_data import CASES,TRAIN
from experiments.v5_summary import verify_group
from experiments.v7_anchor import PARAMS
from experiments.v4_controls import save
from splatgain.v7_anchor import AnchorUpdate

DEST=ROOT/"inference"
KEY="v7_anchor_joint_11.npz"


def export():
    verify_group(ROOT,"anchor",26)
    assert TRAIN==("2_xyz","2_desk","3_long_office_household")
    d=ROOT/"anchor/trained/joint_11"
    r=json.loads((d/"receipt.json").read_text())
    assert r["weights"]==sha(d/"net.pt")and r["steps"]==432 and r["parameters"]==PARAMS
    rows=read(d/"curve.csv")
    assert sha(d/"curve.csv")==r["history"] and len(rows)==432
    assert all(q["packet"]in CASES and q["variant"]in ("real","mix1","mix2","mix3")for q in rows)
    assert all(sum(t["packet"]==s for t in rows)==6 for s in CASES)
    state=torch.load(d/"net.pt",map_location="cpu",weights_only=True)
    net=AnchorUpdate("joint")
    net.load_state_dict(state,strict=True)
    assert {k for k,_ in net.named_parameters()}==set(state)
    assert all(k.endswith((".bias",".weight")) and t.dtype==torch.float32 and torch.isfinite(t).all()for k,t in state.items())
    assert sum(t.numel()for t in state.values())==PARAMS
    DEST.mkdir(exist_ok=True)
    file=DEST/KEY
    if not file.exists():
        with file.with_suffix(".part").open("xb")as f:
            np.savez(f,**{k:v.contiguous().numpy()for k,v in state.items()})
        file.with_suffix(".part").replace(file)
    with zipfile.ZipFile(file)as z:
        assert z.testzip()is None and not z.comment
        assert sorted(z.namelist())==sorted(k+".npy"for k in state)
    with np.load(file,allow_pickle=False)as a:
        assert all(np.array_equal(a[k],v.numpy())for k,v in state.items())
    numbers=dict(file=KEY,sha256=sha(file),size=file.stat().st_size,params=PARAMS,tensors=len(state),
                 original=r["weights"],parent=r["prior"],steps=r["steps"])
    save("inference",[numbers])
    print(numbers)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    export()
