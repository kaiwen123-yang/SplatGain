"""Freeze one writing-only colour pass *before* any learned modification."""
import json
import os
import struct
import sys

import numpy as np
import torch

from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_sources import TUM,read
from experiments.v4_controls import save
from experiments.v8_adjoint import compile_lib
from experiments.v8_condition_data import HERE,KEYS,read_case,source
from experiments.v8_store import init,gpu,parts,store,reopen
from splatgain.v8_adjoint import transport
from splatgain.v8_finish import sealed

DEST=ROOT/"protected_color"


@torch.no_grad()
def make(s,publish=True):
    init()
    pair,packet=read_case(s)
    _,c,z,k,t,_,_=source(s)
    h=compile_lib()
    col=transport(pair,gpu(t),k,gpu(z.astype("f")*.2),gpu(c,torch.uint8),h,anchored=True,batch=2)
    before=(HERE/s/"input.bin").read_bytes()
    size,=struct.unpack_from("<I",before)
    a,b=(sealed(buf,v.cpu().numpy(),color=True)for buf,v in zip(
        (before[4:4+size],before[4+size:]),col,strict=True))
    data=before[:4]+a+b
    arrays=parts(data)
    changed=[]
    for x,y in zip(parts(before),arrays,strict=True):
        assert np.array_equal(x[:,:11],y[:,:11])
        changed.append(int((x[:,11:]!=y[:,11:]).any(1).sum()))
    if s in TUM:
        # Compare against the identical initial reconstruction of the unedited control.
        from experiments.v8_isolate import HOME,LABELS
        path=HOME/s/"guarded__separate.bin"
        record,=[v for v in json.loads((HOME/s/"sealed.json").read_text())if v["arm"]=="guarded__separate"]
        assert sha(path)==record["field"] and len(LABELS)==42
        ref=parts(path.read_bytes())
        for x,y in zip(ref,arrays,strict=True):
            assert np.array_equal(x[:,:11],y[:,:11])
            assert np.abs(x[:,11:]-y[:,11:]).max()<1.01/255.
    info=dict(scene=s,bytes=len(data),frames=len(t),groups=len(packet["x"]),old_color=changed[0],new_color=changed[1])
    print(info,flush=True)
    if publish:
        dst=DEST/s
        dst.mkdir(parents=True,exist_ok=False)
        atomic(dst/"sealed.json",[store(dst,"base",data,len(before))])
        save("protected_color_"+s,[info])


def paint(packet,pair):
    x=packet["x"].clone()
    for i,g in enumerate(pair):
        x[...,20*i:20*i+3]=g[packet["ids"][...,i],11:14]
    return dict(packet,x=x)


def colored(s):
    _,packet=read_case(s)
    (_,data),=reopen(DEST/s,("base",))
    pair=tuple(gpu(v)for v in parts(data))
    return pair,paint(packet,pair)


def queue():
    tasks={s:(set(),"v8_condition_color",[s],[f"protected_color/{s}/base.bin",
            f"protected_color/{s}/sealed.json",f"results/protected_color_{s}.csv"])for s in KEYS}
    run("protected_color",tasks,5)
    save("protected_color",[v for s in KEYS for v in read(ROOT/f"results/protected_color_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        make(sys.argv[1])
    else:
        queue()
