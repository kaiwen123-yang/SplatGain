"""Prepare independent multi-view ray incidences for the existing sealed v3ah training states."""
from hashlib import sha256
from pathlib import Path
import sys
import time

import cv2
import torch
import sg_ray_support as raster

from experiments.v3ah_examples import (RUN, OUT as PARENT, TRAIN, IN, LABEL, PER, tensor_id, load,
                                        read, publish, digest, stored)
from experiments.v3ah_fit import load_example
from splatgain.v3au_rays import rasterize, packet, expectation
from splatgain.v3ah_choices import Board,options

ROOT = RUN/"rays"
LIB = Path(raster.__file__)
OUT = RUN/"results/v3au"
SPEC = dict(count=6,groups=3,width=1.)


def encoding():
    f = Path(__file__).resolve()
    home = f.parents[1]/"src/splatgain"
    code = [f,home/"v3au_rays.py",home/"v3x_compact.py",home/"v3z_edges.py",home/"native/ray_support.cpp"]
    return sha256("".join(digest(k) for k in code).encode()).hexdigest()


def ray_table(obj,depth,workers=3):
    def array(k):
        return obj[k].detach().cpu().numpy()
    return rasterize(raster,array("field"),array("owner"),array("T"),array("K"),depth,
                     workers=workers,**SPEC)


def stem(s,i):
    return ROOT/"training"/s/("%03d"%int(i))


def verify_memory(source, rays):
    assert rays["blocks"]==len(source["T"])*192
    p = packet(rays,"cpu")
    assert p.blocks==len(source["features"])*192
    assert (p.survival>=0.).all() and (p.survival<=1.).all()
    assert (p.survival[:,0]>=p.survival[:,1]).all()
    b = Board(**source["board"])
    _,ok = options(b)
    assert (b.available[p.tile].any(1)).all()
    uniform = ok.float()/ok.sum(1,keepdim=True)
    a = expectation(p,uniform)
    assert a.min()>-1.e-6 and abs(a.sum(1)-1.).max()<1.e-5
    unique = int(torch.unique(p.tile).numel())
    active = int(b.available.any(1).sum())
    return dict(sampled=p.rays//p.groups,partitions=p.rays,eligible=int(torch.unique(p.ray).numel()),
                incidences=len(p.tile),splats=rays["observed"],touched=unique,active=active,
                front=float(a[:,0].mean()),in_band=float(a[:,1].mean()),late=float(a[:,2].mean()))


def build(s,one=False):
    assert s in TRAIN and not set(IN)&set(LABEL)
    items = [q for q in read(PARENT/"examples.csv") if q["scene"]==s]
    assert len(items)==PER
    states,meta = load("smooth",s,device="cpu")
    code,lib = encoding(),digest(LIB)
    data = []
    for q in items[:1 if one else len(items)]:
        start = time.monotonic()
        ident = int(q["example"])
        key = stem(s,ident)
        key.parent.mkdir(exist_ok=True,parents=True)
        receipt = key.with_suffix(".csv")
        artifact = key.with_suffix(".pt")
        assert (meta["sensor"],meta["track"])==(q["sensor"],q["track"])
        if receipt.is_file():
            row,=read(receipt)
            assert row["parent"]==q["sha"] and row["table"]==digest(artifact)
            assert row["code"]==code and row["lib"]==lib
            data.append(row)
            continue
        src = load_example(q)
        timing = [int(q["first"])+i for i in IN]
        assert torch.equal(states.T[timing],src["T"]) and torch.equal(states.K,src["K"])
        depth = states.depth[timing].reshape(-1,120,160).numpy()
        # Only the 12 visible RGB-D sensors enter this pass. The target tensors
        # contained in the existing training file are never arguments of the raster.
        rays = ray_table(src,depth)
        check = verify_memory(src,rays)
        stored(artifact,rays)
        rec = dict(scene=s,example=ident,parent=q["sha"],code=code,lib=lib,
                   depths=tensor_id(states.depth[timing]),table=digest(artifact),
                   bytes=artifact.stat().st_size,**check,cpu_stage_s=time.monotonic()-start)
        publish(key.parent,key.name,[rec])
        data.append(rec)
        if ident%8==0:
            print(s,ident,check,flush=True)
    print("inputs",s,len(data),flush=True)


def audit():
    current = encoding()
    library = digest(LIB)
    rows = []
    for q in read(PARENT/"examples.csv"):
        name = stem(q["scene"],q["example"])
        model = name.with_suffix(".pt")
        r,=read(name.with_suffix(".csv"))
        assert all(q[k]==r[k] for k in ("scene","example"))
        assert q["sha"]==r["parent"] and r["code"]==current and digest(model)==r["table"]
        assert int(r["bytes"])==model.stat().st_size and r["lib"]==library
        assert 0<int(r["touched"])<=int(r["active"])<=12*192
        assert 0<int(r["eligible"])<=int(r["partitions"])==3*int(r["sampled"])
        assert abs(sum(float(r[k]) for k in ("front","in_band","late"))-1.)<2.e-6
        rows.append(r)
    assert len(rows)==144==len({r["table"] for r in rows})
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"inputs",rows)
    print("verified",len(rows),sum(int(q["incidences"]) for q in rows),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=="audit":
        audit()
    else:
        build(sys.argv[1],sys.argv[-1]=="one")
