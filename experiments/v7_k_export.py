"""Local mixed-precision K export for the native implementation. No optimizer or trajectories."""
import sys
import os
import hashlib
import struct
import torch
import numpy as np
from experiments.v7_aperture_fit import location,verify,ROOT,MODELS,setup,sha,emit,read
from experiments.v7_k_equations import PLACE
from experiments.v5_summary import verify_group


def pack(weights):
    chunks=[]
    names=[]
    def take(name,half=False):
        names.append(name)
        value=weights[name]
        assert value.dtype==torch.float32 and value.isfinite().all()
        t=value.to(dtype=torch.bfloat16).view(torch.uint16)if half else value
        piece=t.contiguous().numpy().tobytes()
        assert len(piece)%4==0
        chunks.append(piece)
    def block(key,norm=False):
        take(key+".weight",not norm)
        take(key+".bias")
    take("positions")
    for prefix in ("embed","choose"):
        block(prefix+".0")
        block(prefix+".2")
    block("read.0")
    block("read.1",True)
    for i in range(6):
        prefix="layers."+str(i)+"."
        for a in ("norm","qkv","proj","ffn.0","ffn.1","ffn.3"):
            block(prefix+a,a in ("norm","ffn.0"))
    for prefix in ("first","refine"):
        block(prefix+".0",True)
        block(prefix+".1")
    block("feedback.0")
    block("feedback.2")
    block("feedback.3",True)
    block("final.0")
    block("final.2")
    assert len(set(names))==len(names)==len(weights)and set(names)==set(weights)
    return b"".join(chunks)


def export(k,j):
    m,_=verify(k,j)
    source=location(k,j)/"model.pt"
    weights=torch.load(source,mmap=True,map_location="cpu",weights_only=True)
    payload=pack(weights)
    header=struct.pack("<8sIIII32s32s",b"SGKNET01",MODELS.index(k),j,m["parameters"],6,
                       bytes.fromhex(m["weights"]),hashlib.sha256(payload).digest())
    p=PLACE/(k+"_"+str(j)+".sgk")
    if not p.is_file():
        p.with_suffix(".part").write_bytes(header+payload)
        p.with_suffix(".part").replace(p)
    assert p.read_bytes()==header+payload
    return dict(kind=k,seed=j,model=m["weights"],parameters=m["parameters"],size=p.stat().st_size,
                payload=hashlib.sha256(payload).hexdigest(),file=sha(p))


if __name__=="__main__":
    setup()
    j=int(sys.argv[1])
    verify_group(ROOT,"aperture_fit_"+str(j),5)
    PLACE.mkdir(exist_ok=True)
    items=[export(k,j)for k in MODELS]
    emit.save("k_native_export_"+str(j),items)
