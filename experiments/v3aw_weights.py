"""Deterministic inference-only BF16 export. Exclude optimizer, examples, trajectories and evaluation data."""
from hashlib import sha256
import struct
import sys
import torch

from experiments.v3ah_examples import RUN, read, publish, digest
from experiments.v3w_learn import params_hash

ROOT=RUN/"inference"
OUT=RUN/"results/v3aw"
TYPES=("joint","plain","pool","external","pose","ray")
HEADER=struct.Struct("<8s6I32s32s")
MAGIC=b"SGTX0001"


def restore(family,kind,seed):
    if family=="ah":
        from splatgain.v3ah_choices import Revision
        path=RUN/f"alternatives/fit/{kind}_{seed}/checkpoint.pt"
        receipt=path.parent/"receipt.csv"
    elif family=="au":
        from splatgain.v3au_revision import Revision
        path=RUN/f"rays/fit/{kind}_{seed}/final.pt"
        receipt=path.parent/"receipt.csv"
    else:
        raise ValueError("unknown family")
    row,=read(receipt)
    if digest(path)!=row["checkpoint"]:
        raise ValueError("training record changed")
    state=torch.load(path,mmap=True,map_location="cpu",weights_only=True)
    assert state["kind"]==kind and state["seed"]==seed and state["code"]==row["code"]
    net=Revision(70,kind)
    net.load_state_dict(state["model"])
    assert params_hash(net)==row["final"]
    return net.eval(),row


def layout(n):
    yield "input.0",70,768
    yield "input.1",0,768
    yield "message.0",n,768
    yield "message.1",0,768
    for i in range(6):
        d=f"layers.{i}."
        for name,width,height in (("norm",0,768),("qkv",768,2304),("proj",768,768),
                                  ("ffn.0",0,768),("ffn.1",768,3072),("ffn.3",3072,768)):
            yield d+name,width,height
    for i in range(2):
        yield f"heads.{i}.0",0,768
        yield f"heads.{i}.1",768,9


def payload(net,size):
    data=dict(net.named_parameters())
    parts=[]
    for key,inp,out in layout(size):
        weight=data.pop(key+".weight").detach().cpu().contiguous()
        bias=data.pop(key+".bias").detach().cpu().contiguous()
        assert tuple(weight.shape)==((out,inp) if inp else (out,)) and tuple(bias.shape)==(out,)
        assert torch.isfinite(weight).all() and torch.isfinite(bias).all()
        if inp:
            h=weight.to(torch.bfloat16).view(torch.uint16).numpy().astype("<u2").tobytes()
            bias=bias.to(torch.bfloat16).float()
        else:
            h=weight.numpy().astype("<f4").tobytes()
        parts.extend((h,bias.numpy().astype("<f4").tobytes()))
    assert not data
    return b"".join(parts)


def verify(path,net,row):
    raw=path.read_bytes()
    head=HEADER.unpack(raw[:HEADER.size])
    magic,size,kind,seed,dim,layers,n,old,blob=head
    assert (magic,kind,seed,dim,layers)==(MAGIC,TYPES.index(row["kind"]),int(row["seed"]),70,6)
    assert size==net.message[0].in_features
    assert n==int(row["parameters"]) and old.hex()==row["final"]
    assert sha256(raw[HEADER.size:]).digest()==blob
    assert raw[HEADER.size:]==payload(net,size)


def export(family,kind,seed):
    net,row=restore(family,kind,seed)
    size=net.message[0].in_features
    assert size==(29 if family=="ah" else 66)
    blob=payload(net,size)
    header=HEADER.pack(MAGIC,size,TYPES.index(kind),seed,70,6,int(row["parameters"]),
                       bytes.fromhex(row["final"]),sha256(blob).digest())
    d=ROOT/"weights"
    d.mkdir(exist_ok=True,parents=True)
    path=d/f"{family}_{kind}_{seed}.sgnet"
    if not path.exists():
        tmp=path.with_suffix(".part")
        tmp.write_bytes(header+blob)
        tmp.replace(path)
    verify(path,net,row)
    return dict(family=family,kind=kind,seed=seed,channels=size,parameters=row["parameters"],
                checkpoint=row["checkpoint"],parameters_sha=row["final"],export=digest(path),
                bytes=path.stat().st_size)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(2)
    family=sys.argv[1]
    seed=int(sys.argv[2])
    OUT.mkdir(exist_ok=True,parents=True)
    records=[export(family,k,seed) for k in TYPES[:4 if family=="ah" else 6]]
    publish(OUT,f"{family}_weights_{seed}",records)
    print("verified",[(q["kind"],q["bytes"]) for q in records],flush=True)
