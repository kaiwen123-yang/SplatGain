"""Matched CUDA depth-only vs seven general renderer calls. No fitting or query frames."""
import argparse
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import room,FOLDS,Tiled,MENU,apply
from experiments.s2_inputs import write
from splatgain.multidepth import MultiDepth


def run(name,root,backend,shared):
    _,_,frames,items = room(root,name)
    rows = []
    for i,(field,reg) in enumerate(items):
        views = frames[3*i:3*i+3]
        axes = views[-1].pose[:3,:3]
        def reference():
            maps = {k:apply(field,np.where(reg>=0,j,0),axes) for j,k in enumerate(MENU)}
            return [{k:backend(f,v.K,v.pose,v.size)[0][...,5].copy() for k,f in maps.items()}
                    for v in views]
        def fast():
            return [shared(field,reg,axes,v) for v in views]
        if i==0:
            reference()
            fast()
        order = [0,1] if i%2==0 else [1,0]
        results,ms = [None,None],[None,None]
        for j in order:
            start = perf_counter_ns()
            results[j] = (reference,fast)[j]()
            ms[j] = (perf_counter_ns()-start)/1e6
        pixels,errors = 0,0
        for full,compact in zip(*results,strict=True):
            for k in MENU:
                pixels += full[k].size
                errors += int(np.count_nonzero(full[k]!=compact[k]))
        if errors:
            raise AssertionError((name,i,errors))
        rows.append(dict(after=(i+1)*3,first=order[0],pixels=pixels,differences=errors,ms=ms))
    print(name,np.median([r["ms"] for r in rows],axis=0),flush=True)
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a fresh output")
    backend = Tiled("cuda",blur_var=.09/16)
    shared = MultiDepth(backend)
    clips = {k:run(k,a.work,backend,shared) for k in (*FOLDS,"meeting")}
    write(a.output,dict(scope="Three map views per prefix, paired timings in ms: original then shared.",clips=clips))
