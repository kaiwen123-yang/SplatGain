"""Reproducible write-only support statistics for the second fit."""
import os
import sys
import json
import torch
from experiments.v5_data import ROOT,DEV,BANK,CASES,sha,run,atomic
from experiments.v4_sources import preload
from experiments.v5_packets import inputs
from experiments.v6_data import packet
from splatgain.v6_budget import evidence

DEST=ROOT/"credits"


def credited(s,train=False):
    b=packet(s,train)
    f=DEST/s
    q=json.loads((f/"seal.json").read_text())
    assert sha(BANK/s/"seal.json")==q["source"] and sha(f/"support.pt")==q["data"]
    b["credit"]=torch.load(f/"support.pt",map_location="cuda",weights_only=True)
    assert b["credit"].shape==(len(b["field"]),10)
    return b


def write(s):
    c,z,K,T,g=inputs(BANK/s)
    # Return an ordinary tensor for later training, via a sealed file.
    info=evidence(torch.tensor(g,device="cuda"),z,K,T)
    d=DEST/s
    d.mkdir(exist_ok=True,parents=True)
    torch.save(info.cpu(),d/"support.part")
    (d/"support.part").replace(d/"support.pt")
    atomic(d/"seal.json",dict(source=sha(BANK/s/"seal.json"),data=sha(d/"support.pt")))


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        torch.cuda.set_per_process_memory_fraction(.12)
        preload()
        for s in sys.argv[1:]:
            write(s)
    else:
        groups=[list(CASES+DEV)[i::6]for i in range(6)]
        run("credits",{str(i):(set(),"v6_credit",q,[f"credits/{s}/seal.json"for s in q])for i,q in enumerate(groups)},6)
