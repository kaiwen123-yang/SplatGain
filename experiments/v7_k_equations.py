"""Replay the independent, native 2,048-ray elimination against the training implementation."""
import os
import sys
from pathlib import Path
import ctypes
import torch
from experiments.v7_aperture_fit import setup,window,VALID,ROOT,VERSIONS
from experiments.v7_map import emit,run,read
from experiments.v5_summary import verify_group
from splatgain.v7_aperture_solve import solve

PLACE=ROOT/"k_native"


def packed(x):
    source=x["render"][...,3:]
    return torch.cat([source,x["levels"][...,[2,5]],x["trust"][...,None],
                *(x[k].flatten(-2)for k in ("camera","previous","insert"))],-1).float().contiguous()


def check(s):
    setup()
    lib=ctypes.CDLL(str(PLACE/"equations.so"))
    op=lib.k_equations
    op.restype=ctypes.c_int
    op.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]
    rows=[]
    torch.manual_seed(143)
    for v in VERSIONS:
        for i in (1,7,14):
            b,y=window(s,v,i,i%3)
            x=packed(b)
            assert x.shape==(1,32,64,37)
            for scale in (.25,2.):
                raw=torch.randn(1,32,64,20,device=x.device)*scale
                for deleted in (True,False):
                    ref=solve(raw,b,deleted)
                    keys=("message","old","birth","pose")
                    values=[x.new_empty(ref[k].shape)for k in keys]
                    torch.cuda.synchronize()
                    status=op(*(t.data_ptr()for t in (x,raw,*values)),int(deleted))
                    assert status==0
                    rec=dict(scene=s,condition=v,frame=i,scale=scale,deleted=int(deleted))
                    for k,t in zip(keys,values,strict=True):
                        error=(t-ref[k]).abs()
                        assert error.isfinite().all()
                        rec[k]=float(error.max())
                        rec[k+"_avg"]=float(error.mean())
                        rec[k+"_rel"]=float((error/(1.+ref[k].abs())).max())
                    rows.append(rec)
    emit.save("k_equations_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        check(sys.argv[1])
    else:
        verify_group(ROOT,"aperture_data",24)
        run("k_equations",{s:(set(),"v7_k_equations",[s],[f"results/k_equations_{s}.csv"])for s in VALID},2)
        values=[q for s in VALID for q in read(ROOT/f"results/k_equations_{s}.csv")]
        emit.save("k_equations",values)
        print({k:max(float(v[k])for v in values)for k in ("message","old","birth","pose")})
