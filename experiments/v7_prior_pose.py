"""Recover the original non-query odometry and fixed X1 camera service. No query images are opened."""
import os
import sys
import json
from pathlib import Path
import hashlib
import numpy as np
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_sources import legacy,read

HOME=ROOT/"prior_frame"
FOLDS=(1,2,3)


def generate(fold):
    assert fold in FOLDS
    with legacy():
        from experiments.v3r_localize import Lap,localize,LINK,LAPS,queries,lap
        from experiments.v3j_protocol import verify
    rig=Path(os.environ["COR"])
    parent=rig/"paths"
    base=parent/str(fold)
    held=parent/str(next(i for i in LAPS if i!=fold))
    identity,src=verify(base)
    _,other=verify(held)
    raw={int(v["id"]):v["sha"]for v in other if lap(int(v["id"]))==fold}
    assert all(i%8!=4 for i in raw)
    K=np.load(base/"K.npy")
    assert np.array_equal(K,np.load(held/"K.npy"))
    with np.load(base/"track.npz")as values:
        reference=dict(zip(values["ids"],values["poses"],strict=True))
    assert set(reference)=={int(r["id"])for r in src}
    assert set(reference).isdisjoint(raw)and all(lap(i)!=fold and i%8!=4 for i in reference)
    path=rig/"sg-v3k/odom"
    target=Lap(path,held/"frames",K,fold)
    training=[Lap(path,base/"frames",K,i,mode="dense")for i in LAPS if i!=fold]
    ns=np.load(Path(os.environ["LAST"])/"corridor/indoor_retry_1219/eval_ns.npy")
    graph,_,pose=localize(target,training,reference,LINK,ns,fold,include_sensors=True)
    original=np.load(base/"graph.npy")
    X=np.load(base/"queries.npy")
    assert np.array_equal(np.isfinite(graph),np.isfinite(X))
    error=float(np.nanmax(np.abs(graph-original)))
    assert error<1.e-6,error
    seq=np.array(queries(fold),dtype="i8")
    assert set(seq).isdisjoint(raw) and set(seq).isdisjoint(pose)
    valid=np.isfinite(X[seq]).all((1,2))
    before=np.full((len(seq),4,4),np.nan)
    check=before.copy()
    for j,i in enumerate(seq):
        if not valid[j]:
            continue
        assert i-1 in raw and i-1 in pose and (i-1)%8==3
        assert ns[i-1]<ns[i] and ns[i+1]>ns[i]
        transform=X[i]@np.linalg.inv(graph[i])
        before[j]=transform@pose[i-1]
        if i-4 in raw and i-4 in pose:
            check[j]=transform@pose[i-4]
    assert np.array_equal(np.isfinite(before),np.isfinite(X[seq]))
    dest=HOME/str(fold)
    dest.mkdir(exist_ok=True,parents=True)
    file=dest/"camera.npz"
    with file.with_suffix(".tmp").open("wb")as stream:
        np.savez(stream,order=seq,valid=valid,baseline=X[seq],previous=before,earlier=check,K=K,graph=graph[seq])
    file.with_suffix(".tmp").replace(file)
    metadata=dict(fold=fold,views=len(seq),lost=int((~valid).sum()),aux=int(np.isfinite(check).all((1,2)).sum()),
                error=error,query=sha(base/"queries.npy"),track=sha(base/"track.npz"),output=sha(file))
    atomic(dest/"seal.json",metadata)
    print(fold,len(seq),metadata["lost"],metadata["aux"],error)


def load(fold):
    d=HOME/str(fold)
    info=json.loads((d/"seal.json").read_text())
    assert info["output"]==sha(d/"camera.npz")
    with np.load(d/"camera.npz",allow_pickle=False)as data:
        return {k:data[k] for k in data.files}


def measurements(fold,numbers):
    from lz4.frame import decompress
    with legacy():
        from experiments.v3j_protocol import verify,LAPS,lap,queries
    folder=Path(os.environ["COR"])/"paths"/str(next(i for i in LAPS if i!=fold))
    _,other=verify(folder)
    path={int(t["id"]):t["sha"]for t in other if lap(int(t["id"]))==fold}
    excluded=set(queries(fold))
    for value in numbers:
        assert value in path and value%8 in (0,3) and value not in excluded
        raw=decompress((folder/"frames"/str(value)).read_bytes())
        assert len(raw)==1536000 and hashlib.sha256(raw).hexdigest()==path[value]
        yield np.frombuffer(raw,"<u2",offset=921600).reshape(480,640).astype("f")*.001


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        generate(int(sys.argv[1]))
    else:
        tasks={str(i):(set(),"v7_prior_pose",[str(i)],[f"prior_frame/{i}/camera.npz",f"prior_frame/{i}/seal.json"])
               for i in FOLDS}
        run("prior_sensor",tasks,2)
        data=[load(i)for i in FOLDS]
        assert sum(len(z["order"])for z in data)==1158 and sum(int((~z["valid"]).sum())for z in data)==6
