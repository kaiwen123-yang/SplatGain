"""Registered TUM RGB-D to the map produced by the protected residual editor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import struct
from time import perf_counter
from .v7_stream import digest
from .v8_pipeline import schedule

K=(131.25,131.25,79.625,59.625)


def observations(path):
    import numpy as np
    from scipy.spatial.transform import Rotation
    with (path/"gt_trajectory.csv").open()as f:
        data=list(csv.DictReader(f))
    t=np.tile(np.eye(4),(len(data),1,1))
    t[:,:3,3]=[[float(q["p"+k])for k in "xyz"]for q in data]
    t[:,:3,:3]=Rotation.from_quat([[float(q["q"+k])for k in "xyzw"]for q in data]).as_matrix()
    x=np.memmap(path/"coarse.bin",offset=16,mode="r",
                dtype=[("c","u1",(120,160,3)),("z","<u2",(120,160))])
    if len(x)!=len(t)or not np.isfinite(t).all():
        raise ValueError("unmatched or invalid camera stream")
    return t,x["c"],x["z"]


def infer(folder,native,model,chunk,workers,batch,*,intrinsics=K,preparation=None):
    import numpy as np
    import torch
    from .v3x_compact import unpack
    from .v5_wire import decode
    from .v8_adjoint import transport
    from .v8_finish import sealed
    from .v8_condition import condition

    def now():
        torch.cuda.synchronize()
        return perf_counter()
    with torch.no_grad():
        if preparation is None:
            start=now()
            t,c,z=observations(folder/"tracker/mav0")
            g=unpack((folder/"seed.sg16").read_bytes())
            begin=now()
            guarded,packet=condition(g,c,z,intrinsics,t,native/"guard.so",threads=workers,group=model is not None)
            prepared=now()
        else:
            if model is None or preparation.folder!=folder or intrinsics!=K:
                raise ValueError("a prepared packet must belong to this map and camera")
            t,c,z=preparation.stream
            guarded,packet=preparation.guarded,preparation.packet
            start,begin,prepared=preparation.times
        correction_begin=prepared if preparation is None else now()
        fields=tuple(torch.as_tensor(decode(v),device="cuda")for v in guarded)
        color=transport(fields,torch.as_tensor(t,device="cuda",dtype=torch.float),intrinsics,
            torch.as_tensor(z.astype("f")*.2,device="cuda"),torch.as_tensor(np.ascontiguousarray(c),device="cuda"),
            native/"adjoint.so",anchored=True,batch=batch)
        # The same RGB bytes enter the physical map and the descriptors seen by the editor.
        for i,(v,x) in enumerate(zip(fields,color,strict=True)):
            v[:,11:14]=(x*255.).round()/255.
            if packet is not None:
                packet["x"][...,20*i:20*i+3]=v[packet["ids"][...,i],11:14]
        corrected=now()
        groups=0
        maximum=0.
        if model is not None:
            groups=len(packet["x"])
            fields,_,_=model(fields,packet,chunk=chunk)
            maximum=float(model.summary()[:,0].max())
        solved=now()
        if model is None:
            a,b=(sealed(v,y.cpu().numpy(),color=True)for v,y in zip(guarded,color,strict=True))
        else:
            a,b=(sealed(v,y.cpu().numpy())for v,y in zip(guarded,fields,strict=True))
    final=folder/"field.bin"
    with final.open("xb")as stream:
        stream.write(struct.pack("<I",len(a)))
        stream.write(a)
        stream.write(b)
    identity=digest(final)
    return dict(frames=len(t),detail=min(16,len(t)),width=160,groups=groups,total_old=len(fields[0]),
                total_new=len(fields[1]),field=identity,size=final.stat().st_size,max_error=maximum,
                inputs_s=begin-start,support_s=prepared-begin,pairing_s=0.,solver_s=solved-corrected,
                correction_s=corrected-correction_begin,pack_s=perf_counter()-solved)


def load(kind,weights,checksum):
    import torch
    from .v7_service import initialize
    initialize()
    if kind=="none":
        return None
    from .v8_residual import ProtectedEditor
    with torch.device("meta"):
        model=ProtectedEditor(kind)
    if weights.suffix==".npz":
        from .v8_weights import load_weights
        load_weights(model,weights,checksum)
    else:
        if digest(weights)!=checksum:
            raise ValueError("incorrect model digest")
        model.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu",mmap=True),assign=True)
    for layer in model.modules():
        if isinstance(layer,torch.nn.Linear):
            layer.bfloat16()
    return model.cuda().eval()


def process(inputs,destination,native,kind,weights=None,checksum="",threads=16,chunk=32,workers=4,batch=2):
    os.umask(0o077)
    if not inputs or len(set(inputs))!=len(inputs) or min(chunk,workers,batch,threads)<=0:
        raise ValueError("invalid stream request")
    if (kind=="none" and (weights is not None or checksum)) or (kind!="none" and (not weights or not checksum)):
        raise ValueError("editor and weights disagree")
    destination.mkdir(exist_ok=False,parents=True)
    tic=perf_counter()
    records=[]
    with ThreadPoolExecutor(1)as tracker,ThreadPoolExecutor(1)as builder:
        jobs=schedule(inputs,destination,native,threads,tracker,builder)
        import torch
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        model=load(kind,weights,checksum)
        torch.cuda.synchronize()
        load_s=perf_counter()-tic
        for i,task in enumerate(jobs):
            src,metadata=task.result()
            folder=destination/f"{i:04d}"
            assert src==folder/"tracker/mav0"
            began=perf_counter()
            result=infer(folder,native,model,chunk,workers,batch)
            torch.cuda.empty_cache()
            assert metadata["writes"]==result["frames"]==metadata["scheduled"]
            record=dict(index=i,**metadata,**result,mapping_s=perf_counter()-began,ready_s=perf_counter()-tic)
            (folder/"result.json").write_text(json.dumps(record,allow_nan=False))
            records.append(record)
    info=dict(records=records,load_s=load_s,model=checksum,kind=kind,mode="protected",
              limit=16,cap=8,ratio=.65,threads=threads,chunk=chunk,support_threads=workers,color_batch=batch,
              tracker=digest(native/"track"),seed=digest(native/"seed.so"),clearance=digest(native/"guard.so"),
              adjoint=digest(native/"adjoint.so"),allocated=torch.cuda.max_memory_allocated(),
              reserved=torch.cuda.max_memory_reserved())
    (destination/"session.json").write_text(json.dumps(info,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True,nargs="+")
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--kind",choices=("odds","joint","plain","pool","outer","quadratic","pool_native","none"),
                   default="odds")
    p.add_argument("--weights",type=Path)
    p.add_argument("--sha256",default="")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--chunk",type=int,default=32)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--color-batch",type=int,default=2)
    a=p.parse_args()
    process(a.input,a.destination,a.native,a.kind,a.weights,a.sha256,a.threads,a.chunk,a.workers,a.color_batch)


if __name__=="__main__":
    main()
