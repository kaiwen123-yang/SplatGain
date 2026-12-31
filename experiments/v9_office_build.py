"""Fixed old-system anchors for the new office. No test images are decoded here."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.v4_queue import run,sha,atomic,ROOT
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v9_office_input import registered,SPLITS,OFFICE,slots
from experiments import v8_icl_go as go
from experiments.v8_icl_strong import configuration
from experiments.v8_grid import binary,bundle,constructor,verify
from experiments.v8_store import init
from experiments.v8_balance import Retry
from experiments.v8_support_field import LIB as SUPPORT
from experiments.v8_direction_check import LIB as VIEW
from splatgain.v8_context import means,reshape,SIZE
from splatgain.v8_direction import finish,native
from splatgain import v8_residual as solver

ARTIFACTS=OFFICE/"anchors"
CONTROL=OFFICE/"go"
ARMS=("base","odds","vector","context","mass","mild")


def tag(j,m,w):
    return f"{j}_{m}_{w}"


def sources(j,m,w):
    t,c,z,k=registered(j,m,w)
    row,=[r for r in read(ROOT/"results/v9_office_writes.csv")if r["sensor"]==m and r["path"]==j and int(r["width"])==w]
    return t,c,z,k,row["stream"]


def external(j,m,w):
    import cv2
    cv2.setNumThreads(1)
    t,c,z,k,h=sources(j,m,w)
    name=tag(j,m,w)
    with TemporaryDirectory(dir=ROOT/"tmp",prefix="office-")as tmp,patch.multiple(
            go,SMALL=k,slots=slots,configure=configuration(w)):
        row=go.perform(CONTROL/name,(t,c,z),name,Path(tmp))
    metadata=json.loads((CONTROL/name/"receipt.json").read_text())
    assert metadata["sensor"]==h and row["writes"]==len(t)
    with patch.object(go,"DEST",CONTROL):
        r,p=go.receipt(name)
    assert row==r and bool(row["valid"])==(p is not None)
    save("v9_office_go_"+name,[row])


def anchors(j,m,w,publish=True,prefix=None):
    import torch
    init()
    verify()
    assert prefix is None or not publish
    t,c,z,k,h=sources(j,m,w)
    lib=binary(w)
    profile=json.loads((ROOT/f"receipts/grid_{w}.json").read_text())
    assert profile["outputs"][lib.relative_to(ROOT).as_posix()]==sha(lib)
    assert sha(SUPPORT)==json.loads((SUPPORT.parent/"module.json").read_text())["module"]
    assert sha(VIEW)==json.loads((VIEW.parent/"code.json").read_text())["binary"]
    if prefix:
        t,c,z=t[:prefix],c[:prefix],z[:prefix]
    g,t,raw=constructor(t,c,z,k,w,4,lib)
    if not prefix:
        assert raw==h
    check=Retry()
    with patch.object(solver,"solve",check):
        data,before,packet,net=bundle(g,t,c,z,k)
    assert check.observed==2*len(packet["x"]) and torch.isfinite(net.summary()).all()
    items=dict(zip(ARMS[:3],data,strict=True))
    stream=t,c,z
    table=means(stream,k)
    items["context"]=table+items["vector"]
    for arm,strength in (("mass",1.),("mild",.25)):
        geom=reshape(items["odds"],stream,k,SUPPORT,strength)
        items[arm]=table+finish(geom,stream,k,native(VIEW),3,batch=2)
    assert tuple(items)==ARMS
    index={}
    rows=[]
    name=tag(j,m,w)
    dest=ARTIFACTS/name
    if publish:
        dest.mkdir(parents=True,exist_ok=False)
    for arm,buf in items.items():
        nodes=sum(len(a)for a in before)
        required=148+20*nodes+(0 if arm in ARMS[:2]else 49+9*nodes)+(SIZE if arm in ARMS[3:]else 0)
        assert len(buf)==required
        if publish:
            p=dest/(arm+".bin")
            with p.open("xb")as f:
                f.write(buf)
            assert p.read_bytes()==buf
            index[arm]={"bytes":len(buf),"field":sha(p)}
        rows.append(dict(scene=name,arm=arm,writes=len(t),points=nodes,size=len(buf),groups=len(packet["x"]),
                         calls=check.observed,retried=check.retried,extended=check.extended,
                         max_error=float(net.summary()[:,0].max())if arm!="base"else 0.))
    if publish:
        doc=read(ROOT/"results/protected_inference.csv")[0]
        assert doc["sha256"]==sha(ROOT/"release"/doc["file"])
        atomic(dest/"record.json",dict(items=index,model=doc["sha256"],stream=raw,programs=[sha(lib),sha(SUPPORT),sha(VIEW)]))
        save("v9_office_anchors_"+name,rows)
    print(name,len(items),len(t),nodes,check.retried,rows[-1]["max_error"],flush=True)
    return items


def queue():
    assert (ROOT/"receipts/v9_office_input.exit").read_text().strip()=="0"
    for r in read(ROOT/"results/v9_office_calibration.csv"):
        if r["variant"]=="published":
            assert float(r["hit2_pct"])>95.
    jobs={}
    for args in SPLITS:
        label=tag(*args)
        files=[f"v9/office/anchors/{label}/{a}.bin"for a in ARMS]
        args=list(map(str,args))
        jobs["field_"+label]=(set(),"v9_office_build",["ours",*args],files+[
                    f"v9/office/anchors/{label}/record.json",f"results/v9_office_anchors_{label}.csv"])
        jobs["reference_"+label]=(set(),"v9_office_build",["external",*args],[
                    f"v9/office/go/{label}/receipt.json",f"results/v9_office_go_{label}.csv"])
    run("v9_office_build",jobs,3)
    for name in ("v9_office_anchors","v9_office_go"):
        save(name,[v for args in SPLITS for v in read(ROOT/f"results/{name}_{tag(*args)}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,mode,j,m,w=sys.argv
        assert (j,m,int(w))in SPLITS
        {"ours":anchors,"external":external}[mode](j,m,int(w))
