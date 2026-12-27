"""Repeat the past-only estimators on the original moving object clock, including the worst prefix."""
import sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

from experiments.v3av_track import prefix,publish,read,digest,RUN
from experiments.v3ar_graph import scope,Video,REAL,END,cutoff,known_clock,estimates
from experiments.v3ar_dense import revised
from splatgain.v3.trajectory import evaluate

ROOT=RUN/"arrival"
OUT=RUN/"results/v3ay"
METHODS=("bridge","anchored")
CHECK=(56,317,370,"full")


def recover(k):
    assert k in CHECK
    where=ROOT/str(k)
    where.mkdir(parents=True,exist_ok=True)
    with scope():
        v=Video(REAL)
        try:
            stop=len(v.times) if k=="full" else cutoff(k)+1
            trajectories=prefix(v,stop)
            base,filtered,log,actions,first,second=trajectories
            assert all(q["index"]<stop and q["index"]%8!=4 for q in log)
            assert all(r["latest"]<r["index"] for r in actions)
            assert len(log)==stop-sum(i<stop for i in v.queries)
            publish(where,"steps",log)
            publish(where,"actions",actions)
            receipts=[]
            for method,prior in zip(METHODS,(base,filtered),strict=True):
                accepted=[j for j in v.writes if j in prior]
                assert accepted[0]==0
                target=where/(method+".npz")
                np.savez(target,ids=accepted,poses=np.stack([prior[j] for j in accepted]))
                receipts.append(dict(key=k,method=method,stop=stop,seen=len(log),scheduled=sum(i<stop for i in v.writes),
                                     tracked=len(accepted),first_s=first,multi_s=second,source=digest(target),
                                     events=digest(where/"steps.csv"),actions=digest(where/"actions.csv")))
            publish(where,"receipt",receipts)
            print(k,stop,len(log),len(base),len(filtered),flush=True)
        finally:
            v.close()


def poses(k,method):
    where=ROOT/str(k)
    record,=[r for r in read(where/"receipt.csv") if r["method"]==method]
    path=where/(method+".npz")
    assert record["source"]==digest(path)
    with np.load(path) as z:
        return dict(zip(z["ids"].tolist(),z["poses"],strict=True))


def verify():
    results=[]
    for k in CHECK:
        folder=ROOT/str(k)
        rows=read(folder/"receipt.csv")
        for r in rows:
            for name,key in (("steps","events"),("actions","actions")):
                p=folder/(name+".csv")
                assert digest(p)==r[key]
                seq=read(p)
                assert seq==read(ROOT/"full"/(name+".csv"))[:len(seq)]
            limited=poses(k,r["method"])
            all_=poses("full",r["method"])
            assert list(limited)==[j for j in all_ if j<int(r["stop"])]
            assert all(np.array_equal(limited[i],all_[i]) for i in limited)
            results.append(dict(**r,identical=1))
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"prefix",results)


def audit():
    verify()
    common,truth=known_clock()
    sparse=poses("full","bridge")
    voted=poses("full","anchored")
    summary=[]
    for key in END:
        stop=cutoff(key)
        available=[j for j in common if j<=stop]
        use=[j for j in available if j in sparse and j in voted]
        assert use[0]==available[0] and len(use)>=32
        arms=dict(before=estimates(key,"before"),all=estimates(key,"all"),
                  adjacent=revised(key,"adjacent"),bridge=sparse,anchored=voted)
        for name,T in arms.items():
            anchor=T[use[0]]@np.linalg.inv(truth["known"][use[0]])
            ref=np.stack([anchor@truth["known"][j] for j in use])
            estimate=np.stack([T[j] for j in use])
            delta=np.linalg.inv(ref)@estimate
            pos=np.linalg.norm(delta[:,:3,3],axis=1)
            rot=np.degrees(Rotation.from_matrix(delta[:,:3,:3]).magnitude())
            measures=evaluate(estimate,ref)
            summary.append(dict(cut=key,method=name,planned=len(available),matched=len(use),
                         own=sum(j in T for j in available),anchor_cm=100.*np.sqrt(np.mean(pos**2)),
                         tail_cm=100.*np.sqrt(np.mean(pos[-32:]**2)),median_deg=np.median(rot),
                         tail_deg=np.median(rot[-32:]),ate_cm=100.*measures["ate_rmse_m"],
                         step_cm=100.*measures["rpe_translation_rmse_m"],
                         step_deg=np.degrees(measures["rpe_rotation_rmse_rad"])))
    publish(OUT,"poses",summary)
    print("observed",len(summary),"prefix diagnostics",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    arg=sys.argv[1]
    if arg=="audit":
        audit()
    else:
        recover(arg if arg=="full" else int(arg))
