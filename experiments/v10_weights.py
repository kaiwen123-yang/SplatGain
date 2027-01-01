"""Export only verified TUM fitting weights, never checkpoint state or source recordings."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from experiments.v10_protocol import KINDS,SEEDS,digest,run_root,write_table

HERE=Path(__file__).resolve().parents[1]/"results/v10"
TAG="iros-v10-surface-20270101"
NAMES={f"SplatGain-v10-{k}-{n}.npz":(k,n) for k in KINDS for n in SEEDS}


def bundle(root,name):
    import torch
    from splatgain.v10_learn import Joint
    k,n=NAMES[name]
    rec=json.loads((root/"status"/f"E{n}.json").read_text())
    folder=root/f"E{n}"
    assert rec["exit"]==0 and digest(folder/"seal.json")==rec["seal"]
    seal=json.loads((folder/"seal.json").read_text())
    src=folder/k/"model.pt"
    summary=json.loads((folder/k/"verified.json").read_text())
    assert (summary["kind"],summary["step"],summary["seed"])==(k,600,n)
    assert summary["model"]==digest(src)==seal["files"][k+"/model.pt"]
    state=torch.load(src,map_location="cpu",mmap=True,weights_only=True)
    with torch.device("meta"):
        expected=Joint(k).state_dict()
    assert len(state)==92 and list(state)==list(expected)
    arrays={}
    for key,t in state.items():
        assert key.startswith(("embed.","blocks.","return_message.","explain."))
        assert t.shape==expected[key].shape and t.dtype==torch.float32 and torch.isfinite(t).all()
        arrays[key]=t.numpy()
    assert sum(v.size for v in arrays.values())==42989678
    data=BytesIO()
    np.savez(data,**arrays)
    data.seek(0)
    with np.load(data,allow_pickle=False)as check:
        assert list(check.files)==list(state) and all(np.array_equal(a,check[key]) for key,a in arrays.items())
    meta=dict(file=name,tag=TAG,training=rec["commit"],kind=k,seed=n,step=600,arrays=92,params=42989678,
              bytes=len(data.getbuffer()),sha256=sha256(data.getbuffer()).hexdigest())
    return data,meta


def read_npz(f):
    import torch
    from splatgain.v10_learn import Joint
    with (HERE/"weights.csv").open()as stream:
        item,=[r for r in csv.DictReader(stream)if r["file"]==f.name]
    assert digest(f)==item["sha256"] and f.stat().st_size==int(item["bytes"])
    with torch.device("meta"):
        net=Joint(item["kind"])
    with np.load(f,allow_pickle=False)as x:
        assert x.files==list(net.state_dict())
        state={k:torch.from_numpy(x[k])for k in x.files}
    net.load_state_dict(state,strict=True,assign=True)
    return net.eval()


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest",action="store_true")
    group.add_argument("--emit",choices=NAMES)
    group.add_argument("--check",type=Path)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(1)
    if args.check:
        print(read_npz(args.check).variant,"verified")
        return
    root=run_root()
    if args.emit:
        with (HERE/"weights.csv").open()as stream:
            row,=[v for v in csv.DictReader(stream) if v["file"]==args.emit]
        data,meta=bundle(root,args.emit)
        assert row=={k:str(v)for k,v in meta.items()}
        sys.stdout.buffer.write(data.getbuffer())
        return
    from experiments.v8_public_weights import training_inputs
    from experiments.v10_next import approved,PACKS,FITS
    from experiments.v10_queue import checked
    assert approved(root)
    training_inputs(root.parent)
    for stage in PACKS+FITS:
        checked(root,stage)
    rows=[]
    for name in NAMES:
        data,meta=bundle(root,name)
        print(name,meta["bytes"],flush=True)
        rows.append(meta)
        del data
    assert len({r["sha256"]for r in rows})==12
    write_table(root/"weights.csv",rows)


if __name__=="__main__":
    main()
