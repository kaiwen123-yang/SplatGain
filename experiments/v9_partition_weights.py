"""Emit only the 92 floating parameter tensors from TUM-only option training."""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.v9_partition_check import HERE,table,MODELS,SEEDS,SIZE,FIT,INTERNAL
from experiments.v8_public_weights import training_inputs,digest

TAG="iros-v9-partition-20270101"
CASES=tuple((name,int(n))for name in MODELS for n in SEEDS)


def entries():
    values=table(HERE/"partition_weights.csv")
    assert len(values)==len(CASES)==len({q["sha256"]for q in values})==12
    for (kind,n),r in zip(CASES,values,strict=True):
        assert r["file"]==f"SplatGain-v9-partition-{kind}-{n}.npz"and r["tag"]==TAG
        assert (kind,n)==(r["kind"],int(r["seed"]))and int(r["params"])==SIZE
        assert int(r["step"])==600 and int(r["arrays"])==92
    return values


def bundle(root,kind,n,full=False):
    import torch
    from splatgain.v9_partition import Editor
    assert (kind,n)in CASES
    group="v9_partition_train"
    base=root/"receipts"
    role=f"fit_{kind}_{n}"
    top=json.loads((base/f"{group}.json").read_text())
    receipt=base/f"{group}_{role}.json"
    assert not top["failed"]and top["done"][role]==digest(receipt)
    doc=json.loads(receipt.read_text())
    assert doc["exit"]==0 and doc["inputs"]["command"][-3:]==["fit",kind,str(n)]
    folder=root/"v9/partition"/kind/str(n)
    sealed=json.loads((folder/"verified.json").read_text())
    assert sealed["kind"]==kind and sealed["seed"]==n and sealed["step"]==600 and sealed["params"]==SIZE
    model=folder/"model.pt"
    assert sealed["net"]==digest(model)==doc["outputs"][model.relative_to(root).as_posix()]
    if full:
        assert sealed["optimizer"]==digest(folder/"state.pt")
    state=torch.load(model,map_location="cpu",mmap=True,weights_only=True)
    with torch.device("meta"):
        expected=Editor(kind).state_dict()
    assert len(state)==len(expected)==92 and list(state)==list(expected)
    arrays={}
    for k,y in state.items():
        assert y.shape==expected[k].shape and y.dtype==torch.float32 and torch.isfinite(y).all()
        assert k.startswith(("embed.","blocks.","return_message.","explain."))
        arrays[k]=y.numpy()
    assert sum(a.size for a in arrays.values())==SIZE
    out=io.BytesIO()
    np.savez(out,**arrays)
    count=out.tell()
    if full:
        out.seek(0)
        with np.load(out,allow_pickle=False)as f:
            assert list(f.files)==list(arrays)and all(np.array_equal(f[k],a)for k,a in arrays.items())
    return out,dict(kind=kind,seed=n,step=600,params=SIZE,arrays=len(arrays),tag=TAG,
             training=doc["commit"],source=sealed["net"],file=f"SplatGain-v9-partition-{kind}-{n}.npz",
             bytes=count,sha256=sha256(out.getbuffer()).hexdigest())


def manifest(root):
    import torch
    from experiments.v4_controls import save
    from experiments.v9_options import TRAIN,DIAGNOSTIC
    torch.set_num_threads(1)
    assert FIT==TRAIN and INTERNAL==DIAGNOSTIC
    training_inputs(root)
    rec=root/"receipts"
    receipt=json.loads((rec/"v9_options.json").read_text())
    assert not receipt["failed"]and len(receipt["done"])==147
    for s in TRAIN+DIAGNOSTIC:
        for task in (s,"label_"+s):
            p=rec/f"v9_options_{task}.json"
            assert digest(p)==receipt["done"][task]
            job=json.loads(p.read_text())
            assert job["exit"]==0 and all(digest(root/k)==v for k,v in job["outputs"].items())
    data=[]
    for kind,n in CASES:
        arr,r=bundle(root,kind,n,True)
        del arr
        data.append(r)
        print(kind,n,r["bytes"],flush=True)
    assert len(set(x["sha256"]for x in data))==len(data)
    save("v9_partition_weights",data)


def read_npz(file):
    """Validate and load one actual inference artifact without pickle."""
    import torch
    from splatgain.v9_partition import Editor
    entry,=[r for r in entries()if r["file"]==file.name]
    assert digest(file)==entry["sha256"] and file.stat().st_size==int(entry["bytes"])
    with torch.device("meta"):
        model=Editor(entry["kind"])
    with np.load(file,allow_pickle=False)as f:
        assert list(f.files)==list(model.state_dict())
        state={k:torch.from_numpy(f[k])for k in f.files}
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all()for v in state.values())
    model.load_state_dict(state,assign=True,strict=True)
    return model.eval()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    os.umask(0o077)
    p=argparse.ArgumentParser()
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument("--manifest",action="store_true")
    a.add_argument("--queue",action="store_true")
    a.add_argument("--check",type=Path)
    a.add_argument("--emit")
    args=p.parse_args()
    if args.queue:
        from experiments.v4_queue import ROOT,run
        assert (ROOT/"receipts/v9_partition_train.exit").read_text().strip()=="0"
        run("v9_partition_export",{"manifest":(set(),"v9_partition_weights",["--manifest"],
             ["results/v9_partition_weights.csv"])},1)
    elif args.manifest:
        manifest(Path(os.environ["SG_RUN"]))
    elif args.emit:
        import torch
        torch.set_num_threads(1)
        ref,=[v for v in entries()if v["file"]==args.emit]
        raw,row=bundle(Path(os.environ["SG_RUN"]),ref["kind"],int(ref["seed"]))
        assert {k:str(v)for k,v in row.items()}==ref
        sys.stdout.buffer.write(raw.getbuffer())
    else:
        print(read_npz(args.check).kind,"verified")
