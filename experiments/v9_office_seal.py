"""Read every registered artifact before any office query may be decoded."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
from subprocess import check_output
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read
from experiments.v8_overview import check,digest
from experiments.v8_grid import binary
from experiments.v8_native import NATIVE,verify as native
from experiments.v8_ray_compare import SOURCE
from experiments.v9_office_input import poses,slots
from experiments.v9_office_build import sources,tag,ARTIFACTS,OFFICE,CONTROL,go,SUPPORT,VIEW
from experiments.v9_office_extra import SPLITS,FULL,anchors,reopen
from experiments.v9_office_source import TASKS,verify
from experiments.v9_peaks import LIB
from experiments.v9_partition_weights import entries
from experiments.v9_partition_train import TARGET

CODE=Path(__file__).resolve().parents[1]
OPEN=OFFICE/"opening.json"
TABLES=("office_seal","office_methods","office_models","office_cameras")
GROUPS=("v9_office_source","v9_office_input","v9_office_build","v9_office_extra",
        "v9_partition_train","v9_partition_export")
PATHS=("docs/V9_OFFICE.md",*(f"experiments/v9_{s}.py"for s in (
    "options","partition_train","partition_maps","office_source","office_input","office_build","office_extra",
    "office_seal","office_score","office_check","render","peaks","measure_check","check","strips",
    "partition_maps_check","partition_check","office_build_check","office_input_check")),
    *(f"experiments/v8_{s}.py"for s in ("icl_go","icl_strong","direction_check","support_field","ray_compare",
                                     "grid","store","balance","radiance","grade","panel","overview")),
    *(f"experiments/{s}.py"for s in ("v5_score","v3o_controls","eth_maps","v3h_render")),
    *(f"src/splatgain/{s}.py"for s in ("v9_partition","v9_options","v9_strips","v9_peaks","v8_context",
        "v8_unranged","v8_deploy","v8_residual","v8_bound","v8_groups","v8_schur","v8_support",
        "v8_direction","v8_rendered","v8_ray_depth","v8_radiance","v7_observe","v5_wire","v3af_shape")),
    "src/splatgain/native/v8_ray_depth.cu","src/splatgain/native/v9_peaks.cu")


def git(*args):
    return check_output(["git",*args],cwd=CODE)


def camera_file(j,t):
    stamps=[1000*10**9+round((n-1)*1.e9/30)for n in slots(j)[0]]
    rows=["timestamp,px,py,pz,qx,qy,qz,qw"]
    for time,M in zip(stamps,t,strict=True):
        q=Rotation.from_matrix(M[:3,:3]).as_quat()
        rows.append(str(time)+","+",".join(format(float(x),".17g")for x in (*M[:3,3],*q)))
    return sha256(("\n".join(rows)+"\n").encode()).hexdigest()


def artifacts(args):
    j,m,w=args
    name=tag(*args)
    data,doc=anchors(name)
    assert doc["programs"]==[digest(f)for f in (binary(w),SUPPORT,VIEW)]
    assert doc["model"]==read(ROOT/"results/protected_inference.csv")[0]["sha256"]
    ext=json.loads((CONTROL/name/"receipt.json").read_text())
    with patch.object(go,"DEST",CONTROL):
        report,file=go.receipt(name)
    assert ext["sensor"]==doc["stream"]
    assert report["writes"]==len(slots(j)[0])
    rows=[]
    for a,buf in data.items():
        rows.append(dict(scene=name,family="anchor",arm=a,size=len(buf),field=sha256(buf).hexdigest()))
    rows.append(dict(scene=name,family="external",arm="go",size=report["size"],field=digest(file)if file else"NA"))
    extra={}
    if args in FULL:
        extra=reopen(name,data["mass"])
        for a,buf in extra.items():
            rows.append(dict(scene=name,family="supplement",arm=a,size=len(buf),field=sha256(buf).hexdigest()))
    return rows,data,file,extra


def identifiers():
    v,=read(ROOT/"results/protected_inference.csv")
    f=ROOT/"release"/v["file"]
    assert digest(f)==v["sha256"]
    yield dict(method="odds",seed=11,file=v["file"],source=v["source"],weights=v["sha256"])
    for r in entries():
        path=TARGET/r["kind"]/r["seed"]/"model.pt"
        assert digest(path)==r["source"]
        yield dict(method=r["kind"],seed=r["seed"],file=r["file"],source=r["source"],weights=r["sha256"])


def libraries():
    binaries=native()
    lp=Path(importlib.util.find_spec("lpips").origin).parent/"weights/v0.1/squeeze.pth"
    sq=Path(torch.hub.get_dir())/"checkpoints/squeezenet1_1-b8a52dc0.pth"
    ray=ROOT/"tmp"/("depth-"+sha(SOURCE)[:24]+"-120.so")
    items=(NATIVE/"guard.so",NATIVE/"adjoint.so",binary(160),binary(640),SUPPORT,VIEW,LIB,ray,lp,sq,
           Path(os.environ["GOENV"])/"equal/okvis2x_app_synchronous")
    assert digest(items[-1])==go.clock.BINARY
    for f in items:
        yield f.name,digest(f)
    yield "go_config",go.PARAMS


def methods(revision):
    assert re.fullmatch("[a-f0-9]{40}",revision)and len(set(PATHS))==len(PATHS)
    for f in PATHS:
        blob=git("show",revision+":"+f)
        assert blob==(CODE/f).read_bytes()
        yield dict(commit=revision,category="source",name=f,sha256=sha256(blob).hexdigest())
    for name,h in libraries():
        yield dict(commit=revision,category="binary",name=name,sha256=h)


def registered():
    for group in GROUPS:
        assert (ROOT/f"receipts/{group}.exit").read_text().strip()=="0"
        state=json.loads((ROOT/f"receipts/{group}.json").read_text())
        info,_=check(ROOT,group,state,True)
        print(group,info["children"],info["outputs"],flush=True)
    for task in TASKS:
        verify(task)
    maps=[]
    cameras=[]
    for args in SPLITS:
        j,m,w=args
        label=tag(*args)
        t,c,z,k,h=sources(*args)
        idx=slots(j)
        ext=json.loads((CONTROL/label/"receipt.json").read_text())
        signature=camera_file(j,t)
        assert signature==ext["input_camera"]and h==ext["sensor"]
        q=poses(j)
        assert np.array_equal(t,np.stack([q[i]for i in idx[0]]))
        ref=sha256(np.stack([q[i]for i in idx[1]]).astype("<f8").tobytes()).hexdigest()
        manifest=OFFICE/("clean"+j)/"manifest.json"
        expected=json.loads(manifest.read_text())["files"]
        sealed={name:value for name,value in expected.items()if name.startswith("sealed/")}
        assert len(sealed)==len(idx[1])*2
        evaluation=sha256(json.dumps(sealed,sort_keys=True).encode("ascii")).hexdigest()
        cameras.append(dict(scene=label,writes=len(t),queries=len(idx[1]),stream=h,input_pose=signature,
                     query_pose=ref,query_manifest=evaluation,external_receipt=digest(CONTROL/label/"receipt.json")))
        rows,*_=artifacts(args)
        maps.extend(rows)
    assert len(maps)==424 and len({(v["scene"],v["family"],v["arm"])for v in maps})==424
    return maps,cameras


def seal():
    if OPEN.exists():
        raise RuntimeError("office is already open")
    rev=git("rev-parse","HEAD").decode().strip()
    maps,cameras=registered()
    outputs=maps,list(methods(rev)),list(identifiers()),cameras
    for name,rows in zip(TABLES,outputs,strict=True):
        save("v9_"+name,rows)


def validate(commit):
    if not re.fullmatch("[a-f0-9]{40}",commit):
        raise ValueError("provide the full published receipt commit")
    group=json.loads((ROOT/"receipts/v9_office_seal.json").read_text())
    receipt=ROOT/"receipts/v9_office_seal_inventory.json"
    assert group==dict(done=dict(inventory=digest(receipt)),failed={})
    registered_files=json.loads(receipt.read_text())["outputs"]
    store={}
    for name in TABLES:
        src=f"results/v9_{name}.csv"
        dst=f"results/v9/{name}.csv"
        assert registered_files[src]==digest(ROOT/src)
        assert git("show",commit+":"+dst)==(ROOT/src).read_bytes()==(CODE/dst).read_bytes()
        store[name]=read(ROOT/src)
    r=store["office_methods"][0]["commit"]
    assert list(methods(r))==store["office_methods"]
    assert [{k:str(x)for k,x in row.items()}for row in identifiers()]==store["office_models"]
    return dict(commit=commit,revision=r,files=registered_files)


def authorize(commit):
    """A single durable marker is written only after reading all registered files and manifests again."""
    proof=validate(commit)
    maps,cameras=registered()
    for name,entries in (("office_seal",maps),("office_cameras",cameras)):
        current=read(ROOT/f"results/v9_{name}.csv")
        assert [{k:str(a)for k,a in record.items()}for record in entries]==current
    if OPEN.exists():
        assert json.loads(OPEN.read_text())==proof
    else:
        with OPEN.open("x",encoding="ascii")as f:
            json.dump(proof,f,sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
    return proof


if __name__=="__main__":
    os.umask(0o077)
    if not __debug__:
        raise RuntimeError("enable assertions")
    if not sys.argv[1:]:
        run("v9_office_seal",{"inventory":(set(),"v9_office_seal",["inventory"],
              [f"results/v9_{name}.csv"for name in TABLES])},1)
    elif sys.argv[1:]==["inventory"]:
        seal()
    else:
        raise ValueError("unexpected action")
