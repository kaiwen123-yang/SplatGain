"""Numerical check on four actual maps. No RGB-D query used."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import TUM,read
from experiments.v8_clearance import source,DEST,ARMS
from experiments.v8_store import init,gpu,reopen,parts
from splatgain.v8_adjoint import transport
from splatgain.v8_tint import correct

SOURCE=Path(__file__).resolve().parents[1]/"src/splatgain/native/v8_adjoint.cu"


def compile_lib():
    dest=ROOT/"tmp"/("adjoint-"+sha(SOURCE)[:24]+"-120.so")
    with dest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dest.exists():
            tmp=dest.with_suffix(".tmp")
            subprocess.run(["nvcc","-std=c++17","-arch=sm_120","-O3","-Xcompiler","-fPIC",
                            "-shared",str(SOURCE),"-o",str(tmp)],check=True)
            tmp.replace(dest)
    return dest


def audit(scene):
    init()
    binary=compile_lib()
    raw=dict(reopen(DEST/scene/"capped",ARMS))["guard"]
    _,(k,t,z,c)=source(scene,"capped")
    g=[gpu(v)for v in parts(raw)]
    t,d,col=gpu(t),gpu(z.astype("f")*.2),gpu(c,torch.uint8)
    rows=[]
    def now():
        torch.cuda.synchronize()
        return perf_counter()
    for anchored in (True,False):
        start=now()
        ref=correct(g,t,k,d,col,step=1,anchored=anchored,mode="pair",batch=2)
        _,expected,_=next(ref)
        ref.close()
        duration=now()-start
        for batch in (1,2,4):
            start=now()
            actual=transport(g,t,k,d,col,binary,anchored=anchored,batch=batch)
            elapsed=now()-start
            for i,(x,y)in enumerate(zip(expected,actual,strict=True)):
                err=(x-y).abs()
                code=((x*255).round()-(y*255).round()).abs()
                row=dict(scene=scene,weight="anchor"if anchored else "unit",batch=batch,bank=i,
                         writes=len(t),channels=x.numel(),max_error=err.max().item(),
                         mean_error=err.double().mean().item(),changed=int((code>0).sum()),
                         max_code=int(code.max()),reference_s=duration,transport_s=elapsed)
                print(row,flush=True)
                assert row["max_code"]<=1 and row["max_error"]<1.e-4 and row["mean_error"]<1.e-6
                rows.append(row)
    save("adjoint_"+scene,rows)


def queue():
    jobs={s:(set(),"v8_adjoint",[s],[f"results/adjoint_{s}.csv"])for s in TUM}
    run("adjoint",jobs,4)
    save("adjoint",[r for s in TUM for r in read(ROOT/f"results/adjoint_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        assert sys.argv[1]in TUM
        audit(sys.argv[1])
    else:
        queue()
