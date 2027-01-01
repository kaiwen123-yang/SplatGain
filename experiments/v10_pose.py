"""Hold RGB-D, mask and field fixed. Swap only the evaluation camera."""
from collections import Counter
from itertools import islice
import os
import subprocess
import time
import numpy as np
import torch
from experiments.v10_maps import split,held_views,queries,layers,init,library,counts,geometry,read
from experiments.v10_protocol import run_root,record,digest,check_code,seal,write_table,TUM
from experiments.v10_queue import checked
from experiments.v8_real_grid import frames
from experiments.v9_repose import coordinates
from experiments.v8_ray_compare import frozen_output,READS
from splatgain.v10_surface import split_mask

ARMS=("base","order","signed","opposite")
CAMERAS=("tracker","rgb","depth")


def source(s):
    t=frames(s,640)[0]
    valid,known,test=coordinates(s,t)
    _,use=split_mask(torch.arange(len(t))%2)
    use=use.numpy()
    index=use[valid]
    assert valid[use].all()
    coords={k:known[k][index] for k in CAMERAS}
    q=list(held_views(split(s)[1]))
    assert np.array_equal(np.stack([f[0] for f in q]).astype("f"),coords["tracker"].astype("f"))
    # Use the same float-valued writing pose as in A for the exact control.
    coords["tracker"]=np.stack([f[0]for f in q])
    yield "held",q,coords
    q=list(queries(s))
    assert np.allclose(np.stack([f[0]for f in q]),test["rgb"],atol=5.e-6,rtol=0.)
    yield "query",q,dict(rgb=np.stack([f[0]for f in q]),depth=test["depth"])


@torch.inference_mode()
def one(root,s):
    raw=root/"A"/s
    fields={a:tuple(g for g,_ in layers((raw/(a+".bin")).read_bytes())) for a in ARMS}
    ray=library()
    rows=[]
    keys=[READS.index(k)for k in ("expected","band_ray")]
    for subset,items,cameras in source(s):
        for label,mats in cameras.items():
            assert len(items)==len(mats)
            it=iter((t,*item[1:]) for t,item in zip(mats,items,strict=True))
            totals={}
            while batch:=list(islice(it,4)):
                ctx=geometry(batch)
                truth,valid=ctx[3:5]
                for name,field in fields.items():
                    z=frozen_output(field,ctx,ray)[0][...,keys]
                    if name=="base":
                        ref=z
                    for j,m in enumerate(("expected","band_ray")):
                        d=z[...,j]
                        _,r=counts(torch.stack((ref[...,j],d),-1),ctx)
                        diff=d.double()-truth
                        hit=(d>0)&valid
                        r.update(near2=(hit&(diff<-.02)).sum(),far2=(hit&(diff>.02)).sum())
                        totals.setdefault((name,m),Counter()).update(r)
            for (a,m),x in totals.items():
                v=dict(scene=s,subset=subset,pose=label,arm=a,reader=m,views=len(mats),
                       **{k:int(y)for k,y in x.items()})
                if label==("tracker" if subset=="held" else "rgb"):
                    old,=[r for r in read(root/"A"/(s+".csv"))if r["subset"]==subset and
                          r["arm"]==a and r["reader"]==m]
                    assert all(v[k]==int(old[k])for k in (*x,"views"))
                rows.append(v)
            print(s,subset,label,len(mats),flush=True)
    return rows


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    init()
    root=run_root()
    check_code(root)
    checked(root,"A")
    dest=root/"Pose"
    dest.mkdir()
    rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    info=dict(stage="Pose",commit=rev,exit=1,revision=digest(root/"revision.json"),start_ns=time.time_ns())
    try:
        data=[]
        for s in TUM:
            part=one(root,s)
            write_table(dest/(s+".csv"),part)
            data+=part
        assert len(data)==160
        write_table(dest/"cross.csv",data)
        check_code(root)
        info["seal"]=seal(dest,dict(stage="Pose",commit=rev))
        info["exit"]=0
    finally:
        info["end_ns"]=time.time_ns()
        record(root/"status/Pose.json",info)
