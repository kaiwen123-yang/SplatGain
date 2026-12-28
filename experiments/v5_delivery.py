"""Read model identities, freeze editable banks, and save actual triaxial fields."""
import json
import os
import sys
import time
from functools import lru_cache
import numpy as np
import torch
from splatgain.v5_wire import encode,decode
from splatgain.v5_layers import eliminate,submit
from experiments.v5_fit import packet,restore,SEEDS,KINDS,FITS
from experiments.v5_data import BANK,DEV,PRIVATE,ROOT,sha,atomic,run
from experiments.v4_sources import read
from experiments.v4_controls import save

MAPS=ROOT/"delivery"
BASES=("seed","rule")
SWITCH=("mute","fixed","rotate","round","front","retain")
ARMS=(*BASES,*(f"{k}_{i}" for i in SEEDS for k in (*KINDS,"mute")),
      *(f"{k}_11" for k in SWITCH[1:]))
assert len(set(ARMS))==len(ARMS)==19


def model_plan(a):
    name,seed=a.split("_")
    if name in KINDS:
        return name,int(seed),"on"
    return "joint",int(seed),"shift" if name=="rotate" else name


def predict(b,net,switch):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return net(b,switch)


def training():
    rows=[]
    for seed in SEEDS:
        order=None
        for kind in KINDS:
            d=FITS/f"{kind}_{seed}"
            q=json.loads((d/"receipt.json").read_text())
            assert sha(d/"curve.csv")==q["curve"] and sha(d/"net.pt")==q["weights"]
            curve=read(d/"curve.csv")
            schedule=[(r["step"],r["epoch"],r["packet"]) for r in curve]
            if order is None:
                order=schedule
            assert order==schedule and len(curve)==216
            assert all(int(r["step"])==i and np.isfinite(float(r["grad"])) for i,r in enumerate(curve,1))
            rows.append(dict(**q,**{f"{metric}_{j+1}":np.mean([float(r[metric]) for r in curve[j*72:(j+1)*72]])
                       for j in range(3) for metric in ("loss","core","thin","separation","color","good10")}))
    assert len({q["weights"]for q in rows})==9
    save("training",rows)


def store_field(d,a,g,x,head,weight,b):
    values=g.float().cpu().numpy()
    blob=encode(values)
    restored=decode(blob)
    assert len(restored)==len(g) and np.allclose(restored[:,3:7].__pow__(2).sum(1),1,atol=1.e-5)
    f=d/(a+".sgx")
    f.with_suffix(".part").write_bytes(blob)
    f.with_suffix(".part").replace(f)
    n=len(b["field"])
    old=b["field"].cpu().numpy()
    return dict(arm=a,field=sha(f),model=weight,points=len(g),bytes=len(blob),
                births=int((restored[n:,10]>0).sum()),
                modified=int((np.max(abs(values[:n,:3]-old[:,:3]),1)>1.e-6).sum()),
                anisotropic=int((np.abs(restored[:,7]-restored[:,8])>.00001).sum()),
                translation_mm=float(20*x[:,:3].tanh().norm(dim=1).mean()),
                action=__import__("hashlib").sha256(head.float().cpu().numpy().tobytes()).hexdigest())


@torch.inference_mode()
def build(s):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.17)
    d=MAPS/s
    d.mkdir(exist_ok=True,parents=True)
    b=packet(s)
    n=len(b["features"])
    raw=b["features"].new_zeros(n,192,4,11)
    field=b["field"]
    items=[]
    for a in ARMS:
        start=time.perf_counter()
        weight=""
        if a=="seed":
            g,x,head=field,field.new_zeros(n,6),raw
        elif a=="rule":
            x,u,_=eliminate(b,raw)
            g,head=submit(b,raw,x,u,"on"),raw
        else:
            kind,seed,switch=model_plan(a)
            net,weight=restore(kind,seed)
            g,x,u,head=predict(b,net,switch)
            del net
        if a!="seed":
            assert len(g)==len(field)+int(b["eligible"].sum())
        assert (x[0]==0).all() and torch.isfinite(g).all()
        row=store_field(d,a,g,x,head,weight,b)
        print(s,a,row["births"],row["modified"],round(row["translation_mm"],3),round(time.perf_counter()-start,2))
        items.append(dict(scene=s,bank=sha(ROOT/"packets"/s/"seal.json"),writes=n,**row))
    if "witness" in b:
        assert all(len(field)<=r["points"]<=len(field)+int(b["eligible"].sum()) for r in items)
    else:
        assert len({r["points"] for r in items[1:]})==1
    assert len({r["model"]for r in items if r["model"]})==9
    assert all(sha(d/(r["arm"]+".sgx"))==r["field"] for r in items)
    atomic(d/"sealed.json",items)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        build(sys.argv[1])
    else:
        assert not json.loads((ROOT/"receipts/trained.json").read_text())["failed"]
        training()
        run("fields",{s:(set(),"v5_delivery",[s],[f"delivery/{s}/sealed.json"]) for s in DEV},5)
