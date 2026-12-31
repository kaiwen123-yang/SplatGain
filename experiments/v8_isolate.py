"""Replay identical proposals and one real seed before and after the deployed corrections."""
import hashlib
import json
import os
import struct
import sys

import numpy as np
import torch
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_sources import TUM,read
from experiments.v4_controls import save
from experiments.v8_adjoint import compile_lib as adjoint
from experiments.v8_clearance import compile_lib as support
from experiments.v8_store import gpu,init,parts,store,reopen
from experiments.v8_refit import KINDS,SEEDS,load
from splatgain.v3x_compact import unpack
from splatgain.v5_wire import encode
from splatgain.v7_stream import checked_stream
from splatgain.v8_groups import proposals,pack
from splatgain.v8_sparse import attach
from splatgain.v8_apply import infer,apply
from splatgain.v8_finish import protect


HOME=ROOT/"isolate"
STAGES=("raw","guarded")
VARIANTS=("nobias","misplace","swap","fixed","mute","independent","repeat")
ARMS=("separate","analytic",*(f"{k}_{n}" for n in SEEDS for k in KINDS),*VARIANTS)
LABELS=tuple(stage+"__"+arm for arm in ARMS for stage in STAGES)
K=(131.25,131.25,79.625,59.625)


def state(pair,packet):
    record=hashlib.sha256()
    for value in (*pair,*(v for _,v in sorted(packet.items()))):
        record.update(value.detach().cpu().contiguous().numpy().tobytes())
    return record.hexdigest()


def source(s):
    from splatgain.v7_service import unpack_stream
    row,=[r for r in read(ROOT/"results/complete.csv")if r["scene"]==s and r["arm"]=="joint"and r["rep"]=="0"]
    base=ROOT/"complete/0/joint"
    item=json.loads((base/"session.json").read_text())["records"][int(row["position"])]
    folder=base/f"{int(row['position']):04d}"
    src=folder/"tracker/mav0"
    n=int(row["writes"])
    assert item["camera"]==row["camera"]==sha(src/"gt_trajectory.csv")
    assert item["initial"]==sha(folder/"seed.sg16")
    assert item["sensor"]==checked_stream(src/"coarse.bin",n)
    assert item["field"]==sha(folder/"field.bin")==row["map_id"]
    _,_,_,trajectory,_=unpack_stream(src)
    table=np.memmap(src/"coarse.bin",offset=16,mode="r",dtype=[
        ("c","u1",(120,160,3)),("d","<u2",(120,160))])
    assert len(trajectory)==len(table)==n
    ix=np.linspace(0,n-1,16).round().astype(int)
    t=gpu(trajectory[ix])
    rgb=gpu(table["c"][ix],torch.uint8)
    raw=gpu(table["d"][ix])
    mm=torch.where((raw>=1500)&(raw<=40000),(raw*.2).round(),0.).int()
    old=gpu(unpack((folder/"seed.sg16").read_bytes()))
    new=proposals(t,K,mm,rgb,int(.65*len(old)))
    features=pack(old,new,None,None,t,K,mm,rgb,cap=8,tile=4)
    attach((old,new),features,t,K,mm,rgb,gpu(np.arange(len(t))>=len(t)//2,torch.long))
    assert len(features["x"])==item["groups"] and n==item["writes"]
    assert len(old)==item["total_old"] and len(new)==item["total_new"]
    return src,trajectory,(old,new),features


def actions(pair,packet):
    yield "separate",pair
    yield "analytic",apply(pair,packet,infer(packet))[0]
    def editor(kind,seed):
        model=load(kind,seed)
        for layer in model.modules():
            if isinstance(layer,torch.nn.Linear):
                layer.bfloat16()
        return model
    for seed in SEEDS:
        for kind in KINDS:
            net=editor(kind,seed)
            yield f"{kind}_{seed}",net(pair,packet,chunk=12)[0]
            del net
    net=editor("joint",11)
    for name in VARIANTS:
        yield name,net(pair,packet,variant="live" if name=="repeat" else name,chunk=12)[0]


def container(a,b):
    return struct.pack("<I",len(a))+a+b


@torch.no_grad()
def build(s):
    init()
    dst=HOME/s
    dst.mkdir(parents=True,exist_ok=False)
    binary,lib=support(),adjoint()
    src,t,pair,packet=source(s)
    fixed=state(pair,packet)
    total=148+20*sum(map(len,pair))
    ledger,records=[],[]
    control={}
    for label,fields in actions(pair,packet):
        assert state(pair,packet)==fixed
        raw=tuple(encode(g.cpu().numpy())for g in fields)
        after=protect(raw,src,t,binary,4,"guard_rgb",2,lib)
        for phase,arrays in zip(STAGES,(raw,after),strict=True):
            buf=container(*arrays)
            ledger.append(store(dst,phase+"__"+label,buf,total))
            actual=parts(buf)
            if label=="separate":
                control[phase]=actual
            changes=[]
            for key,g,b in zip(("old","new"),actual,control[phase],strict=True):
                delta=np.abs(g-b)
                changes.append({key+"_xyz_1mm":int((np.linalg.norm(delta[:,:3],axis=1)>.001).sum()),
                                key+"_optical":int((delta[:,7:11]!=0).any(1).sum()),
                                key+"_color":int((delta[:,11:]!=0).any(1).sum())})
            records.append(dict(scene=s,stage=phase,arm=label,frames=len(t),groups=len(packet["x"]),
                                old=len(pair[0]),new=len(pair[1]),size=total,**changes[0],**changes[1]))
    assert [q["arm"]for q in ledger]==list(LABELS)
    atomic(dst/"sealed.json",ledger)
    atomic(dst/"source.json",dict(shared=fixed,seed=sha(src.parents[1]/"seed.sg16"),
            pose=sha(src/"gt_trajectory.csv"),sensor=checked_stream(src/"coarse.bin",len(t))))
    save("isolate_write_"+s,records)


@torch.inference_mode()
def grade(s):
    from experiments.v8_panel import maps,score,validate
    init()
    control=next(v for v in maps(s,False)if v[0]=="compact")
    book=json.loads((HOME/s/"source.json").read_text())
    src,t,pair,packet=source(s)
    assert state(pair,packet)==book["shared"] and sha(src.parents[1]/"seed.sg16")==book["seed"]
    assert checked_stream(src/"coarse.bin",len(t))==book["sensor"] and sha(src/"gt_trajectory.csv")==book["pose"]
    data=dict(reopen(HOME/s,LABELS))
    out=[]
    for phase in STAGES:
        fields=[control]+[(name,tuple(gpu(x)for x in parts(data[phase+"__"+name])),"mix_rgb")for name in ARMS]
        rows=score(s,fields)
        validate(s,rows)
        for r in rows[1:]:
            assert r["ok10"]-rows[1]["ok10"]==r["vs_fix"]-r["vs_break"]
        out.extend(dict(stage=phase,**r)for r in rows)
    save("isolate_score_"+s,out)


def queue():
    tasks={}
    for s in TUM:
        keys=[f"isolate/{s}/{name}.bin"for name in LABELS]
        tasks[s]=(set(),"v8_isolate",["build",s],keys+[
            f"isolate/{s}/source.json",f"isolate/{s}/sealed.json",f"results/isolate_write_{s}.csv"])
    all_maps=set(tasks)
    for s in TUM:
        tasks["read_"+s]=(all_maps,"v8_isolate",["grade",s],[f"results/isolate_score_{s}.csv"])
    run("isolate",tasks,4)
    for tag in ("isolate_write","isolate_score"):
        save(tag,[q for s in TUM for q in read(ROOT/f"results/{tag}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        assert sys.argv[2]in TUM
        {"build":build,"grade":grade}[sys.argv[1]](sys.argv[2])
