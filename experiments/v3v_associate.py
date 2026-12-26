"""Isolate the oriented-surface filter from the v3u editor on the same rays."""
import sys
import json
from hashlib import sha256
from pathlib import Path

import torch
import numpy as np

from experiments.v3v_fields import BASE, C, FIELDS, ledger_input, verify, package, admit
from experiments.v3v_field_score import score, collect, publish, read
from splatgain.v3i_fusion import Ledger, world

PUB = Path(__file__).resolve().parents[1]/"results/v3v"
ADD = ("oriented","half","limit_oriented","limit_half")


def build(n):
    path = BASE / f"boards/{n}/input/ledger"
    root = C / f"maps/{n}"
    meta, _ = verify(C / f"paths/{n}")
    keys, offsets, info = ledger_input(path)
    assert meta["poses"] == info["trajectory"]
    with np.load(root/"pairs.npz") as z:
        sites = z["ids"]
    with np.load(FIELDS/f"{n}/full/field.npz") as z:
        ref, q, scale = z["center"],z["quat"],z["log_scale"]
    data = {a:np.empty((len(ref),15),"f") for a in ADD[:2]}
    small = {a:np.empty((1250000,15),"f") for a in ADD[2:]}
    labels = []
    emitted = [0]
    cams = []
    digest = sha256()
    for j,k in enumerate(keys):
        with np.load(path/f"{k}.npz") as z, np.load(root/f"pack/{j}.npz") as pack:
            ids, pix, v, w, T = z["ids"],z["pixels"],z["values"],z["weight"],z["T"]
            assert np.array_equal(ids,pack["ids"])
            physical = pack["points"]
            weights = pack["weight"]
            kept = admit(pack["grid"],sites[j])
        lo, hi = offsets[j:j+2]
        common = Ledger(ids,pix,v,w).check()[0]
        assert np.array_equal(world(common[:,:3],T).astype("f"),ref[lo:hi])
        assert np.array_equal(scale[lo:hi],physical[:,7:10])
        assert np.allclose(q[lo:hi],physical[:,3:7],atol=2.e-7,rtol=0)
        assert np.all(weights <= w+1.e-6)
        begin = emitted[-1]
        end = begin + len(kept)
        emitted.append(end)
        digest.update(kept.astype("<i8").tobytes())
        cams.append(T)
        changed = np.linalg.norm(physical[:,:3]-ref[lo:hi],axis=1)
        labels.append(dict(fold=n,block=j,rows=len(common),removed=int(((weights[1:]==0)&(w[1:]>0)).sum()),
                           active=int((w[1:]>0).sum()),changed=int((changed>1.e-6).sum()),
                           distance_m=changed.sum(dtype=float)))
        for a, wg in (("oriented",weights),("half",.5*w+.5*weights)):
            values,counts,_ = Ledger(ids,pix,v,wg).check()
            dst = data[a][lo:hi]
            dst[:] = physical
            dst[:,:3] = world(values[:,:3],T)
            dst[:,11:14] = values[:,3:]
            dst[:,14] = counts
            if a == "oriented":
                assert np.allclose(dst,physical,atol=1.e-6,rtol=0.)
            low = small["limit_"+a][begin:end]
            low[:] = dst[kept]
            low[:,7:9] += .5*np.log(len(dst)/len(kept))
    for a in ADD:
        limited = a.startswith("limit_")
        boundaries = emitted if limited else offsets
        arr = small[a] if limited else data[a]
        details = dict(inputs=meta["inputs"], poses=meta["poses"], fold=n, refolded=int(len(ref)),
                       projected_extra=0,ids=digest.hexdigest() if limited else "all")
        package(FIELDS/str(n)/a,arr[:boundaries[-1]],boundaries,cams,details,a)
    publish(BASE/"run/output",f"orient_{n}",labels)


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="collect":
        collect(ADD,key="surface")
        rows = []
        for n in (1,2,3):
            x = read(BASE/"run/output"/f"orient_{n}.csv")
            sums = {k:sum(float(row[k]) for row in x) for k in ("rows","removed","active","changed","distance_m")}
            rows.append(dict(fold=n,blocks=len(x),**sums))
        publish(PUB,"surface_filter",rows)
    else:
        n = int(sys.argv[1])
        if not (BASE/"run/output"/f"orient_{n}.csv").exists():
            build(n)
        score(n,ADD)
