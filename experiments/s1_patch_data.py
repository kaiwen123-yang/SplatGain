"""Map-only features and delayed targets. This pass never opens a query."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s1_footprint import build, poses, CLIPS, Sequence
from splatgain.regional import groups, evidence


def states(path, factor):
    seq = Sequence(path,16)
    raw = seq.mapping()
    base = np.linalg.inv(raw[0].pose)
    frames = poses(raw,base,factor)
    frames[0] = replace(frames[0],pose=np.eye(4))
    prefixes,_ = build(frames)
    return seq,frames,base,prefixes


def make(path,factor):
    seq,frames,_,prefixes = states(path,factor)
    inputs, targets, costs, hashes, counts = [],[],[],[],[]
    for i,(mapper,flags) in enumerate(prefixes):
        j = 3*i+2
        start = time.perf_counter_ns()
        region = groups(mapper, flags["edge"], frames[j])
        x = np.stack([evidence(mapper,region,frames[k]) for k in range(j-2,j+1)],1)
        costs.append((time.perf_counter_ns()-start)/1e6)
        inputs.append(x)
        counts.append(np.bincount(region[region>=0],minlength=48))
        hashes.append(mapper.fingerprint)
        if j+3<len(frames):
            targets.append(np.stack([evidence(mapper,region,frames[k]) for k in (j+1,j+3)],1))
    return dict(sequence=seq.sha,features=np.stack(inputs),targets=np.stack(targets),
                ms=np.array(costs),states=hashes,counts=np.stack(counts))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--folder",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.folder.mkdir(parents=True,exist_ok=False)
    for key,folder in CLIPS.items():
        data = make(args.work/folder/"sequence.json",1. if key=="bonn" else .256)
        print(key,data["features"].shape,np.median(data["ms"]),data["targets"].sum((0,1,2)),flush=True)
        np.savez(args.folder/(key+".npz"), **data)
