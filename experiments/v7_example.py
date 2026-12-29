"""Check the standalone application against one original registered TUM camera stream."""
import json
import os
import torch
import numpy as np
from unittest.mock import patch
from experiments.v7_map import ROOT,sha,read,emit,setup
from pathlib import Path
from experiments.v7_export import KEY,DEST
from experiments.v7_anchor import restore
from experiments.v7_fast import verify
from experiments import v4_read
from splatgain.v7_service import load_weights
from splatgain.v5_wire import decode


def verify_export():
    r,=read(ROOT/"results/inference.csv")
    book=read(ROOT/"results/anchor_training.csv")
    train,=[q for q in book if (q["kind"],q["seed"])==("joint","11")]
    parent,=[q for q in read(Path(__file__).resolve().parents[1]/"results/v3aw/au_weights_11.csv")if q["kind"]=="joint"]
    assert r["original"]==train["weights"] and parent["checkpoint"]==r["parent"]==train["prior"]
    model=load_weights(DEST/KEY,r["sha256"])
    expected,_=restore("joint",11)
    assert all(torch.equal(a,b)for a,b in zip(model.parameters(),expected.parameters(),strict=True))
    checked=[]
    for tag in ("protected","links","light"):
        d=ROOT/("example"if tag=="protected"else "example_"+tag)
        rec=json.loads((d/"result.json").read_text())
        assert rec["model"]==r["sha256"]and rec["policy"]==tag
        assert rec["field"]==sha(d/"field.sgx") and rec["writes"]==72 and rec["bytes"]==72+20*rec["points"]
        assert verify("1_desk",d)["writes"]==72
        checked.append((tag,d/"field.sgx",rec["field"]))
    with patch.object(v4_read,"unpack",decode):
        rows=v4_read.evaluate("1_desk",checked,ROOT/"example_check","symmetric")
    for q in rows:
        if q["arm"]!="protected":
            prior=[t for t in read(ROOT/"results/sprint_maps.csv")if t["scene"]=="1_desk"and t["arm"].startswith(q["arm"])]
            assert abs(float(q["ok10_pct"])-np.mean([float(t["ok10_pct"])for t in prior]))<.03
    emit.save("example",rows)


if __name__=="__main__":
    os.umask(0o077)
    setup()
    verify_export()
