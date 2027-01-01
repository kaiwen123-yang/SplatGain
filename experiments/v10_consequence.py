"""Follow-up to C and D on the same physical files. No fitting labels or test sets."""
import json
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import time

import numpy as np
import torch

from experiments.v10_protocol import TUM, run_root, digest, check_code, record, write_table, seal, verify
from experiments.v10_queue import checked
from experiments.v10_maps import clock, queries, measure, init, read, write_file, layers, SIZE
from experiments.v8_radiance import projected
from splatgain.v10_consequence import attribution,selected
from splatgain import v5_wire as wire
from splatgain.v8_radiance import HEADER,unpack

MODES=("old","new","dual","pooled","swap","reject")
ALL=("base","trim","repeat",*MODES,"dual_rgb","pooled_rgb")


def splice(raw,trial,colour,mask):
    """Copy 17 geometry bytes from exactly one donor. Never re-round the geometry."""
    assert len(raw)==len(trial)==len(colour)
    dest=bytearray(colour[:-32])
    start=HEADER.size+4
    cut=start+int.from_bytes(raw[HEADER.size:start],"little")
    end=HEADER.size+HEADER.unpack_from(raw)[1]
    offset=0
    for a,b in ((start,cut),(cut,end)):
        n=wire.HEADER.unpack_from(raw,a)[1]
        left=a+wire.HEADER.size
        assert raw[a:left]==trial[a:left]==colour[a:left] and left+20*n==b-32
        def block(buf):
            return np.frombuffer(buf,"u1",20*n,left).reshape(n,20)
        base,alt,output=map(block,(raw,trial,dest))
        assert np.array_equal(output[:,:17],base[:,:17])
        use=mask[offset:offset+n]
        output[use,:17]=alt[use,:17]
        assert np.array_equal(output[:,17:],block(colour)[:,17:])
        dest[b-32:b]=sha256(dest[a:b-32]).digest()
        offset+=n
    assert offset==len(mask)
    field=bytes(dest)+sha256(dest).digest()
    unpack(field)
    return field


def build(root,s,folder):
    folder.mkdir()
    prefix,raw,src=clock(s)
    trim=(root/"C"/s/"trim.bin").read_bytes()
    repeat=(root/"D"/s/"repeat.bin").read_bytes()
    assert trim[:SIZE]==prefix==repeat[:SIZE]
    before=layers(raw)
    after=layers(trim[SIZE:])
    v=attribution(before,after,src,projected)
    old,new=(torch.cat([x for x,_ in a])for a in (before,after))
    changed=(old[:,:11]!=new[:,:11]).any(-1)
    bank=(torch.arange(len(v),device=v.device)>=len(before[0][0])).long()
    assert torch.equal(old[:,11:],new[:,11:])
    rows=[]
    for key in MODES:
        which=selected(v,changed,bank,key)
        pick=which.cpu().numpy()
        payload=splice(raw,trim[SIZE:],raw,pick)
        write_file(folder,key,prefix+payload)
        if key in ("dual","pooled"):
            combo=splice(raw,trim[SIZE:],repeat[SIZE:],pick)
            assert all(np.array_equal(a[:,:11],b[:,:11])for a,b in zip(unpack(combo)[0],unpack(payload)[0]))
            write_file(folder,key+"_rgb",prefix+combo)
        rows.append(dict(scene=s,arm=key,eligible=int(changed.sum()),chosen=int(which.sum()),
                         old=int(which[bank==0].sum()),new=int(which[bank==1].sum())))
    write_table(folder/"allocation.csv",rows)
    print("sealed",s,rows[2],flush=True)
    return seal(folder,dict(scene=s))


def grade(root,s,folder,signature,cnn):
    assert verify(folder,signature)["scene"]==s
    fields={a:((root/("D"if a=="repeat"else"C")/s if a in ALL[:3]else folder)/(a+".bin")).read_bytes()
            for a in ALL}
    rows=measure(fields,{},queries(s),dict(task="CD",scene=s,subset="query"),cnn)
    lookup={(v["arm"],v["reader"]):v for v in rows}
    for arm in ("base","trim","repeat"):
        old=read(root/("D"if arm=="repeat"else"C")/(s+".csv"))
        for v in old:
            if v["arm"]==arm:
                row=lookup[arm,v["reader"]]
                assert all(int(v[k])==row[k]for k in ("ok10","ok2","close","miss","r3_hit","r7_hit","sse"))
    for arm in ("dual","pooled"):
        for mode in ("expected","band_ray"):
            a,b=lookup[arm,mode],lookup[arm+"_rgb",mode]
            assert all(a[k]==b[k]for k in ("ok10","ok2","close","miss","r3_hit","r7_hit"))
    print("read",s,len(rows),flush=True)
    return rows


def extra(root):
    from experiments.v3o_controls import metric
    init()
    checked(root,"C")
    checked(root,"D")
    folder=root/"CD"
    folder.mkdir()
    pins={s:build(root,s,folder/s) for s in TUM}
    record(folder/"maps.json",pins)
    cnn=metric()
    results=[]
    for s in TUM:
        data=grade(root,s,folder/s,pins[s],cnn)
        write_table(folder/(s+".csv"),data)
        results+=data
    write_table(folder/"quality.csv",results)
    write_table(folder/"allocation.csv",[v for s in TUM for v in read(folder/s/"allocation.csv")])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    os.umask(0o077)
    root=run_root()
    check_code(root)
    status=root/"status/CD.json"
    assert not status.exists() and not (root/"CD").exists()
    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    info=dict(stage="CD",commit=revision,exit=1,revision=digest(root/"revision.json"),start_ns=time.time_ns())
    try:
        extra(root)
        check_code(root)
        info["seal"]=seal(root/"CD",dict(stage="CD",commit=revision))
        info["exit"]=0
    finally:
        info["end_ns"]=time.time_ns()
        record(status,info)
