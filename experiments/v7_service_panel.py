"""Evaluate the released policies without camera-to-map alignment or file reuse at inference."""
import os
import sys
import torch
import numpy as np
from experiments.v7_map import ROOT,TUM,Seal,source,setup,score,queue,read
from experiments.v7_export import DEST,KEY
from experiments.v7_flow import load
from experiments.v7_fast import read_stream
from splatgain.v7_service import load_weights,map_inputs,POLICIES

STAGE="products"


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.145)
    params,=read(ROOT/"results/inference.csv")
    net=load_weights(DEST/KEY,params["sha256"])
    c,z,k,T,g=source(s,m)
    if s in TUM:
        # The raw batch and the challenge share exactly the same sensor schedule.
        _,_,_,track,e=read_stream(ROOT/"sprint/0/links"/s/"tracker/mav0")
        assert len(track)==len(T)
        if m=="direct":
            assert np.allclose(T,track)
    else:
        e=load(s,"full")
    out=Seal(STAGE,s,m)
    for a in POLICIES:
        blob=map_inputs(net,c,z,k,T,g,e,a)
        out.put(a,blob,model=params["sha256"])
    out.finish(POLICIES)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,POLICIES)
    else:
        queue(STAGE,"v7_service_panel",POLICIES)
