"""Hold optical choices fixed, vary only the response of all non-anchor cameras."""
from types import SimpleNamespace
import sys
import numpy as np
import torch
import cv2

from experiments.v3ah_examples import RUN,DEV,read,publish,digest,deliver
from experiments.v3ah_fit import SEEDS
from splatgain.v3x_compact import unpack, pack
from splatgain.v3az_response import recover,response

PARENT=RUN/"rays"
ROOT=RUN/"response"
OUT=RUN/"results/v3az"
POLICIES=("joint","outside")
TRUST=(0.,.25,.5,.75,1.)


def given(s):
    item,=[r for r in read(RUN/"results/v3au/development.csv") if r["scene"]==s]
    p=PARENT/"development"/s/"source.pt"
    assert item["source"]==digest(p)
    src=torch.load(p,weights_only=True,map_location="cpu",mmap=True)
    frozen=SimpleNamespace(field=src["field"],owner=src["owner"],direction=src["direction"],
                           data=SimpleNamespace(T=src["T"],K=src["K"]))
    return frozen,src["board"],item


def build(s):
    src,b,source=given(s)
    n=len(src.data.T)
    where=ROOT/s
    where.mkdir(exist_ok=True,parents=True)
    rows=[]
    L,y,R=[b[k].double() for k in ("chol","right","white")]
    for seed in SEEDS:
        for policy in POLICIES:
            arm=f"{policy}_{seed}"
            path=PARENT/"maps"/s/arm
            old,=[r for r in read(RUN/"results/v3au/maps.csv") if r["arm"]==arm and r["scene"]==s]
            assert old["board"]==source["source"] and digest(path/"field.sg16")==old["map_id"]
            assert digest(path/"applied.npy")==old["poses"]
            actual=unpack((path/"field.sg16").read_bytes())
            poses=np.load(path/"applied.npy",allow_pickle=False)
            action=recover(src.field.numpy(),actual,src.owner.numpy(),n*192,old["action"])
            u=torch.from_numpy(action)
            baseline=1. if policy=="joint" else 0.
            trials=[("stored",None),("stationary",None)]+[(f"t{int(t*100):03d}",t) for t in TRUST]
            reference=None
            for label,t in trials:
                out=where/arm/label
                out.mkdir(exist_ok=True,parents=True)
                target=out/"field.sg16"
                comparison,raw_decrease,shift,delta="","","",""
                if label=="stored":
                    if not target.exists():
                        target.symlink_to(path/"field.sg16")
                    assert target.samefile(path/"field.sg16")
                else:
                    if t is None:
                        x=torch.zeros(n*6,dtype=torch.double)
                    else:
                        x,gain=response(L,y,R,u.double(),t)
                        raw_decrease=float(gain)
                    points,submitted=deliver(src,x,u.flatten())
                    assert torch.equal(submitted[0],src.data.T[0])
                    prediction=submitted.numpy()
                    if t==0.:
                        reference=prediction.copy()
                    if t is not None:
                        delta=float(1000.*np.linalg.norm(prediction[:,:3,3]-reference[:,:3,3],axis=1).mean())
                    shift=float(1000.*np.linalg.norm(prediction[:,:3,3]-src.data.T[:,:3,3].numpy(),axis=1).mean())
                    if t==baseline:
                        comparison=float(abs(prediction-poses).max())
                        assert comparison<2.e-5
                    g=points.numpy()
                    # These are geometry-only diagnostic views. Retain each endpoint's stored colour.
                    g[:,11:]=actual[:,11:]
                    blob=pack(g)
                    checked=unpack(blob)
                    assert np.array_equal(checked[:,7:],actual[:,7:]) and len(blob)==int(old["bytes"])
                    if not target.exists():
                        tmp=target.with_suffix(".part")
                        tmp.write_bytes(blob)
                        tmp.replace(target)
                    assert target.read_bytes()==blob
                rows.append(dict(scene=s,seed=seed,choice=policy,transform=label,
                             response=t if t is not None else "",writes=n,points=len(actual),action=old["action"],
                             source=old["board"],map_id=digest(target),camera_shift_mm=shift,change_mm=delta,
                             endpoint_error=comparison,quadratic_improvement=raw_decrease))
            print(s,arm,old["action"][:10],flush=True)
    assert len(rows)==42
    publish(where,"closed",rows)


def panel():
    rows=[]
    for s in DEV:
        group=read(ROOT/s/"closed.csv")
        assert len(group)==42 and len({q["source"] for q in group})==1
        for seed in SEEDS:
            for choice in POLICIES:
                block=[q for q in group if q["choice"]==choice and int(q["seed"])==seed]
                assert len(block)==7 and len({r["action"] for r in block})==1
                levels=[r for r in block if r["response"]]
                assert tuple(float(r["response"]) for r in levels)==TRUST
                benefit=[float(r["quadratic_improvement"]) for r in levels]
                assert min(np.diff(benefit))>=0. and benefit[-1]>0.
                for q in block:
                    path=ROOT/s/f"{choice}_{seed}"/q["transform"]/"field.sg16"
                    assert digest(path)==q["map_id"]
        rows.extend(group)
    assert len(rows)==168 and sum(bool(r["endpoint_error"]) for r in rows)==24
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"maps",rows)
    print("verified",len(rows),"maps",flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if sys.argv[1]=="panel":
        panel()
    else:
        assert sys.argv[1] in DEV
        build(sys.argv[1])
