"""Controlled coverage and ten-centimetre admission on the 72-view update, with and without position changes."""
import sys
import os
import json
from unittest.mock import patch
import numpy as np
import torch
from experiments.v7_map import ROOT,source,setup,run,Seal,emit,read,sha,MODES
from experiments.v7_spread_protect_check import STAGE,SCENES,ARMS,LOOKUP
from experiments import v7_loss_cross as paired
from experiments.v5_summary import verify_group
from splatgain.v7_barrier import basis,interval,replace_opacity
from splatgain.v7_lock import opacity
from splatgain.v5_wire import decode


def endpoint(s,m,key):
    folder=ROOT/"spread"/m/"maps"/s
    r,=[q for q in json.loads((folder/"sealed.json").read_text())if q["arm"]==key]
    p=folder/(key+".sgx")
    assert sha(p)==r["field"]
    return p.read_bytes()


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.13)
    c,z,k,T,_=source(s,m)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    start=endpoint(s,m,"joint_empty")
    update=endpoint(s,m,"guard")
    g=decode(start)
    h=decode(update)
    template,x,y,moved=basis(g,h)
    out=Seal(STAGE,s,m)
    summary=[]
    def emit_mask(a,b):
        out.put(a,b)
        u=opacity(b)
        summary.append(dict(scene=s,mode=m,arm=a,old=len(g),moved=int(moved.sum()),points=len(u),
           active=int((u>0).sum()),changed=int((u!=x).sum()),volume=int(abs(u.astype(int)-x).sum())))
    emit_mask("base",replace_opacity(template,x))
    emit_mask("full",replace_opacity(template,y))
    # Same opacity requests and same extended coordinate grid. Limit all requests jointly.
    variations=interval(template,x,y,k,T,d,modes=("coverage","ten"),batch=3)
    for a,(value,counts) in variations.items():
        emit_mask(a,replace_opacity(template,value))
        print(s,m,a,counts,flush=True)
    emit_mask("up",replace_opacity(template,np.maximum(x,y)))
    emit_mask("down",replace_opacity(template,np.minimum(x,y)))
    # Retain only the peak and births on the original, unshifted physical addresses.
    n=len(g)
    old=x.copy()
    old[:n]=opacity(update)[:n]
    old[n+int(moved.sum()):]=opacity(update)[n:]
    emit_mask("peaks",replace_opacity(template,old))
    emit_mask("raised",replace_opacity(template,np.maximum(old,x)))
    emit_mask("lowered",replace_opacity(template,np.minimum(old,x)))
    out.finish(ARMS)
    emit.save(f"{STAGE}_actions_{m}_{s}",summary)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        op,s,m=sys.argv[1:]
        assert s in SCENES and m in MODES and op in ("build","score")
        if op=="build":
            build(s,m)
        else:
            with patch.multiple(paired,INPUTS=LOOKUP,STAGE=STAGE):
                paired.process(s,m)
    else:
        verify_group(ROOT,"spread_build",6)
        jobs={"make_"+m+"_"+s:(set(),"v7_spread_protect",["build",s,m],
              [f"{STAGE}/{m}/maps/{s}/sealed.json",f"results/{STAGE}_actions_{m}_{s}.csv"])
              for m in MODES for s in SCENES}
        first=set(jobs)
        for s in SCENES:
            for m in MODES:
                jobs["read_"+m+"_"+s]=(first,"v7_spread_protect",["score",s,m],[f"results/{STAGE}_{m}_{s}.csv"])
        run(STAGE,jobs,3)
        for suffix in ("","_actions"):
            key=STAGE+suffix
            emit.save(key,[q for m in MODES for s in SCENES for q in read(ROOT/f"results/{key}_{m}_{s}.csv")])
