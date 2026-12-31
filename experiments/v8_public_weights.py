"""A single manifest for the TUM-only training families. No scene or optimizer tensors are exported."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

BASE=Path(__file__).resolve().parents[1]
RESULTS=BASE/"results"/"v8"
TABLE="public_weights"
TAG="iros-v8-controls-20261231"
PRIMARY={("refit","joint",11):("iros-v8-20261231","SplatGain-v8-joint11.npz"),
         ("residual_fit","odds",11):("iros-v8-protected-20261231","SplatGain-v8-odds11.npz")}
SEEDS=(11,29,47)
EARLY=("joint","plain","pool","outer")
GROUPS={"ray_learn":(EARLY,1440,42600286),
        "refit":(EARLY,480,42611050),
        "residual_fit":(("joint","plain","outer","pool","quadratic","pool_native","odds","unprotected"),
                        480,42620266),
        "joint_pose":(("joint","plain","outer","pool","gap","single","unpaired"),480,42620266)}
CASES=tuple((g,k,n)for g,(keys,_,_)in GROUPS.items()for k in keys for n in SEEDS)
assert len(set(CASES))==len(CASES)==69


def identity(key):
    g,k,n=key
    assert key in CASES
    return PRIMARY.get(key,(TAG,f"SplatGain-v8-{g}-{k}-{n}.npz"))


def digest(f):
    with f.open("rb")as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def entries():
    with (RESULTS/(TABLE+".csv")).open(encoding="ascii")as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==len(CASES) and len({r["sha256"]for r in rows})==len(CASES)
    for key,r in zip(CASES,rows,strict=True):
        g,k,n=key
        assert identity(key)==(r["tag"],r["file"])
        assert (g,k,n)==(r["group"],r["kind"],int(r["seed"]))
        assert int(r["params"])==GROUPS[g][2] and int(r["step"])==GROUPS[g][1]
    return rows


def model(key):
    from splatgain.v8_schur import RaySolver
    from splatgain.v8_rendered import RenderedEditor
    from splatgain.v8_residual import ProtectedEditor
    from splatgain.v8_joint_write import JointWriter
    g,k,n=key
    if g=="ray_learn":
        return RaySolver(k,48)
    if g=="refit":
        return RenderedEditor(k)
    if g=="residual_fit":
        return ProtectedEditor("odds"if k=="unprotected"else k)
    assert g=="joint_pose"
    return JointWriter(k)


def training_inputs(root):
    v7=Path(os.environ["SG_V7"])
    from experiments.v8_data import TRAIN,DIAGNOSTIC
    assert len(TRAIN)==60 and len(DIAGNOSTIC)==6
    sequences=("2_xyz","2_desk","3_long_office_household")
    for s in TRAIN+DIAGNOSTIC:
        folder=v7/"inputs"/s
        seal=json.loads((folder/"seal.json").read_text())
        assert seal["scene"]==sequences[int(s[3])] and seal["count"]==12
        assert all(digest(folder/name)==h for name,h in seal["files"].items())
        for group in ("group_data","protected_data","protected_color","birth_data"):
            rec=root/"receipts"/(group+"_"+s+".json")
            gate=json.loads((root/"receipts"/(group+".json")).read_text())
            assert not gate["failed"] and gate["done"][s]==digest(rec)
            job=json.loads(rec.read_text())
            assert job["exit"]==0
            assert all(digest(root/f)==h for f,h in job["outputs"].items())


def bundle(root,key,full=False):
    import torch
    g,k,n=key
    tag,name=identity(key)
    r=root/"receipts"
    parent=json.loads((r/(g+".json")).read_text())
    assert len(parent["done"])==3*len(GROUPS[g][0]) and not parent["failed"]
    role=f"{n}_{k}"
    path=r/(g+"_"+role+".json")
    assert digest(path)==parent["done"][role]
    record=json.loads(path.read_text())
    assert record["inputs"]["command"][-2:]==[k,str(n)] and record["exit"]==0
    home=root/g/k/str(n)
    src=home/"model.pt"
    meta=json.loads((home/"verified.json").read_text())
    assert meta["net"]==digest(src)==record["outputs"][src.relative_to(root).as_posix()]
    assert meta["seed"]==n and meta["kind"]==k and meta["step"]==GROUPS[g][1] and meta["params"]==GROUPS[g][2]
    if full:
        assert meta["optimizer"]==digest(home/"optimizer.pt")
    state=torch.load(src,weights_only=True,map_location="cpu",mmap=True)
    with torch.device("meta"):
        machine=model(key)
    expected=machine.state_dict()
    assert list(state)==list(expected) and all(state[j].shape==v.shape for j,v in expected.items())
    assert all(torch.is_floating_point(v)and v.dtype==torch.float32 for v in state.values())
    arrays={key:v.numpy()for key,v in state.items()}
    assert all(np.isfinite(v).all()for v in arrays.values())
    assert sum(x.size for x in arrays.values())==meta["params"]
    raw=io.BytesIO()
    np.savez(raw,**arrays)
    size=raw.tell()
    checksum=hashlib.sha256(raw.getbuffer()).hexdigest()
    if key in PRIMARY:
        assert digest(root/"release"/name)==checksum
    if full:
        raw.seek(0)
        with np.load(raw,allow_pickle=False)as files:
            assert list(files.files)==list(expected) and all(np.array_equal(files[a],b)for a,b in arrays.items())
    return raw,dict(group=g,kind=k,seed=n,step=meta["step"],params=meta["params"],arrays=len(state),
                    source=meta["net"],training=record["commit"],file=name,tag=tag,bytes=size,sha256=checksum)


def manifest(root):
    import torch
    from experiments.v4_controls import save
    torch.set_num_threads(1)
    training_inputs(root)
    rows=[]
    for key in CASES:
        raw,row=bundle(root,key,True)
        rows.append(row)
        print(row["file"],row["bytes"],flush=True)
        del raw
    assert len({q["sha256"]for q in rows})==len(CASES)
    save(TABLE,rows)


def emit(root,name):
    import torch
    torch.set_num_threads(1)
    ref,=[v for v in entries()if v["tag"]==TAG and v["file"]==name]
    case=(ref["group"],ref["kind"],int(ref["seed"]))
    value,row=bundle(root,case)
    assert {k:str(v)for k,v in row.items()}==ref
    sys.stdout.buffer.write(value.getbuffer())


def check(file):
    row,=[v for v in entries()if v["file"]==file.name]
    assert file.stat().st_size==int(row["bytes"])and digest(file)==row["sha256"]
    with np.load(file,allow_pickle=False)as state:
        assert len(set(state.files))==len(state.files)==int(row["arrays"])
        assert all(state[k].dtype==np.float32 and np.isfinite(state[k]).all()for k in state.files)
        assert sum(state[k].size for k in state.files)==int(row["params"])
    print("verified",file.name,row["params"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    opt=parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--list",action="store_true")
    opt.add_argument("--manifest",action="store_true")
    opt.add_argument("--emit")
    opt.add_argument("--check",type=Path)
    opt.add_argument("--queue",action="store_true")
    args=parser.parse_args()
    if args.check:
        check(args.check)
    elif args.list:
        for v in entries():
            print(v["tag"],v["file"],v["bytes"])
    elif args.queue:
        from experiments.v4_queue import run
        run("public_weights",{"table":(set(),"v8_public_weights",["--manifest"],["results/public_weights.csv"])},1)
    elif args.manifest:
        manifest(Path(os.environ["SG_RUN"]))
    elif args.emit:
        emit(Path(os.environ["SG_RUN"]),args.emit)
