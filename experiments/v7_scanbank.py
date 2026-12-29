"""Generate sealed sensor-only maps and packet features for the preregistered physical-object study."""
import os
import sys
import time
import json
from contextlib import contextmanager
from unittest.mock import patch
import cv2
import torch
import numpy as np
from experiments import v7_collection as data,v7_sources as loader,v7_external as go
from experiments.v7_map import ROOT,run,atomic,sha,emit,setup,read
from experiments.v7_flow import edges
from splatgain.v5_wire import decode,encode
from splatgain.v7_service import load_weights,map_inputs
from splatgain.v7_peel import observe
from splatgain.v7_patch import witness
from splatgain.v7_reveal import geometry
from splatgain.v7_replenish import candidates

STORE=ROOT/"collection"
HERE=ROOT/"object_study"
RELEASE="477af9549e27dd6def3c3984d41c8422d8bb5419af5c938da9364b4912029dd2"
SPLITS={"train":tuple(data.TRAIN),"held":data.AVAILABLE}


def manifest(s):
    assert s in data.ALL
    m=json.loads((STORE/s/"manifest.json").read_text())
    data.validate(s,m)
    # Only image names for the current sensor stream can be returned.
    for row in m["frames"]:
        for key in tuple(data.FIELDS):
            if row["role"]=="query"or key in ("reference","mask"):
                row.pop(key,None)
    return m


@contextmanager
def context():
    with patch.multiple(loader,HERE=HERE,SCENES=data.ALL,manifest=manifest,STORED=STORE):
        yield


def source(s):
    with context():
        return loader.source(s)


def prepare(s):
    r=data.verify(s)
    with context():
        loader.prepare(s)
    d=HERE/"inputs"/s
    q=json.loads((d/"seal.json").read_text())
    assert q["writes"]==q["planned"]==18 and q["queries"]==6
    atomic(d/"data.json",r)


def external(s):
    assert s in data.HELD
    with context(),patch.multiple(go,HERE=HERE,OUT=HERE/"comparison",source=source):
        go.build(s)


def artifact(s):
    with patch.multiple(go,HERE=HERE,OUT=HERE/"comparison"):
        return go.artifact(s)


def sealed(s,key):
    d=HERE/"features"/s
    record=json.loads((d/"seal.json").read_text())
    p=d/key
    assert record["files"][key]==sha(p)
    return p


def evidence(s):
    return torch.load(sealed(s,"evidence.pt"),map_location="cuda",weights_only=True)


@torch.inference_mode()
def generate(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.15)
    c,z,k,T,g=source(s)
    d=HERE/"features"/s
    d.mkdir(exist_ok=True,parents=True)
    model,=read(ROOT/"results/inference.csv")
    assert model["sha256"]==RELEASE
    net=load_weights(ROOT/"inference"/model["file"],RELEASE)
    e=edges(c,z,k)
    raw=map_inputs(net,c,z,k,T,g,e,"protected")
    (d/"protected.sgx").write_bytes(raw)
    base=torch.tensor(decode(raw),device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    dep=torch.tensor(z.astype("f")/5000.,device="cuda")
    obs=observe(rgb,dep,k,T,base,maximum=14).half().float()
    aux=witness(rgb.float()/255.,dep,k,T,obs).half().float()
    assert torch.isfinite(obs).all()and torch.isfinite(aux).all()
    ask=obs[...,9]>.5
    torch.save((obs.half().cpu(),aux[ask].half().cpu()),d/"evidence.pt")
    front=geometry(rgb.float()/255.,dep,k,T,obs)
    field=torch.cat([base,front])
    rear,holes=candidates(field,k,T,dep,rgb,obs,aux)
    cloud=torch.cat([field,rear,holes])
    (d/"candidate.sgx").write_bytes(encode(cloud.cpu().numpy()))
    torch.save(cloud.cpu(),d/"field.pt")
    files={key:sha(d/key)for key in ("protected.sgx","evidence.pt","candidate.sgx","field.pt")}
    rec=dict(scene=s,split="train"if s in data.TRAIN else "held",seed=len(base),front=len(front),
             rear=len(rear),holes=len(holes),candidate=len(cloud),uncertain=int(ask.sum()),
             model=RELEASE,source=sha(HERE/"inputs"/s/"seal.json"),files=files)
    atomic(d/"seal.json",rec)
    print(s,len(cloud),int(ask.sum()))


def summary(split):
    inputs=[];files=[]
    for s in SPLITS[split]:
        path=HERE/"inputs"/s
        q=json.loads((path/"seal.json").read_text())
        q.update(json.loads((path/"data.json").read_text()))
        inputs.append(q)
        record=json.loads((HERE/"features"/s/"seal.json").read_text())
        f=record.pop("files")
        for key,h in f.items():
            assert sha(HERE/"features"/s/key)==h
            record[key.split(".")[0]+"_sha"]=h
        files.append(record)
    emit.save("object_"+split+"_inputs",inputs)
    emit.save("object_"+split+"_features",files)
    if split=="held":
        output=[json.loads((HERE/"comparison"/"runs"/s/"receipt.json").read_text())for s in data.AVAILABLE]
        emit.save("object_held_external",output)


def queue(split):
    tasks={}
    scenes=SPLITS[split]
    # Admission is data availability, never a wall-clock training deadline.
    while True:
        remaining=[k for k in scenes if not (STORE/k/"manifest.json").exists()]
        if not remaining:
            break
        if (ROOT/"receipts"/"collection_incomplete").exists():
            raise RuntimeError("missing source objects "+",".join(remaining))
        time.sleep(5)
    for s in scenes:
        prefix=f"object_study/inputs/{s}/"
        tasks["input_"+s]=(set(),"v7_scanbank",["prepare",s],[prefix+k for k in ("data.json","seal.json","seed.sg16")])
        if split=="held":
            tasks["go_"+s]=({"input_"+s},"v7_scanbank",["external",s],
                [f"object_study/comparison/runs/{s}/receipt.json"])
        tasks["field_"+s]=({"input_"+s},"v7_scanbank",["build",s],[f"object_study/features/{s}/seal.json"])
    run("object_"+split,tasks,4 if split=="train"else 3)
    summary(split)


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]in SPLITS:
        queue(sys.argv[1])
    else:
        request,s=sys.argv[1:]
        assert s in data.ALL
        {"build":generate,"external":external,"prepare":prepare}[request](s)
