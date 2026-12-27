"""Post-freeze causal recovery on all six transfer sequences. Estimation never receives reference poses."""
from collections import Counter
from pathlib import Path
import os
import sys
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.v3ag_transfer import (LOCK,cohort,video_for,eth_data,read,publish,digest)
from experiments.eth_bridge import estimate
from splatgain.v3ab_bridge import Visible,link
from splatgain.v3av_anchors import Vote,combine,select

RUN=Path(os.environ["SG_RUN"])
ROOT=RUN/"anchoring"
OUT=RUN/"results/v3av"
LANES=("dense","bridge","anchored")


class Sensors:
    """Only expose a prefix of the non-query side of the input clock."""
    def __init__(self,video,end):
        self.times=video.times[:end]
        self.queries=[i for i in video.queries if i<end]
        self.writes=[i for i in video.writes if i<end]
        self.name,self.K=video.name,video.K
        self.fetch=video.read
        self.last=-1

    def read(self,i):
        if not self.last<i<len(self.times) or i%8==4:
            raise ValueError("non-causal sensor access")
        self.last=i
        return self.fetch(i)


def motion(v,base):
    # Preserve online poses emitted by the reference bridge. Corrections only
    # see outputs at or before the current write and never edit past poses.
    history,images,rows={}, {}, []
    prev=None
    for i in v.writes:
        rgb,z=v.read(i)
        frame=Visible(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),z.astype("f")/5000.,v.K)
        if i==0:
            assert np.array_equal(base[0],np.eye(4))
            history[i]=base[i].copy()
            images[i]=frame
            prev=i
            rows.append(dict(index=i,status="origin",tests=0,valid=0,agreed=0,change=0.,latest=-1))
            continue
        assert prev is not None and prev<i
        prior=history[prev]@np.linalg.solve(base[prev],base[i]) if i in base else None
        keys=list(images)
        similarity=np.array([images[j].thumb@frame.thumb for j in keys])
        refs=select(keys,similarity,i)
        assert all(j<i for j in refs) and len(refs)==len(set(refs))
        votes=[]
        for j in refs:
            r=link(images[j],frame,"flow") if i-j<=24 else None
            if r is None:
                r=link(images[j],frame,"sift")
            if r is None:
                continue
            transform,info=r
            if i-j>24 and (info["inliers"]<24 or info["supported"]<15):
                continue
            state=history[j]@np.linalg.inv(transform)
            weight=min(info["supported"]/45.,1.)*min(info["cells"]/7.,1.)
            votes.append(Vote(j,state,weight))
        T,agree,change=combine(votes,prior)
        if T is None:
            stage="missing"
        else:
            if prior is None:
                stage="recovered"
            else:
                stage="revised" if agree else "predicted"
                prev=i
            history[i]=T
            images[i]=frame
        rows.append(dict(index=i,status=stage,tests=len(refs),valid=len(votes),agreed=agree,
                         change=change,latest=max(refs,default=-1)))
    assert list(history)==sorted(set(history)) and not set(history)&set(v.queries)
    return history,rows


def prefix(video,end):
    cv2.setRNGSeed(8841)
    start=time.monotonic()
    bridge,log=estimate(Sensors(video,end))
    middle=time.monotonic()
    anchored,decisions=motion(Sensors(video,end),bridge)
    finish=time.monotonic()
    return bridge,anchored,log,decisions,middle-start,finish-middle


def build(s):
    d=ROOT/s
    d.mkdir(exist_ok=True,parents=True)
    with cohort():
        v=video_for(s)
        try:
            base,original=eth_data.track(v,"sensor")
            if (d/"inputs.csv").exists():
                for item in read(d/"inputs.csv"):
                    assert digest(d/(item["lane"]+".npz"))==item["file"]
                return
            inputs=prefix(v,len(v.times))
            old,anchored,steps,events,elapsed,more=inputs
            stop=(len(v.times)//16)*8+1
            B,A,l2,e2,_,_=prefix(v,stop)
            for a,b in ((old,B),(anchored,A)):
                assert list(b)==[i for i in a if i<stop]
                assert all(np.array_equal(a[i],b[i]) for i in b)
            assert steps[:len(l2)]==l2 and events[:len(e2)]==e2
            publish(d,"bridge_events",steps)
            publish(d,"anchor_events",events)
            settings={"dense":base,"bridge":{i:old[i] for i in v.writes if i in old},"anchored":anchored}
            assert set(settings["bridge"])<=set(anchored)
            common=sorted(set.intersection(*(set(vals) for vals in settings.values())))
            assert common and common[0]==0
            rows=[]
            for name,track in settings.items():
                ids=sorted(track)
                assert set(ids)<=set(v.writes)
                T=np.stack([track[i] for i in ids])
                assert not (set(v.queries)&set(track)) and np.array_equal(T[0],np.eye(4))
                assert np.isfinite(T).all() and np.allclose(np.linalg.det(T[:,:3,:3]),1.,atol=1.e-6)
                path=d/(name+".npz")
                np.savez(path,index=ids,poses=T,common=common)
                _,_,sensor=v.mapping(ids)
                if name=="dense":
                    assert sensor==original["sensor"]
                rows.append(dict(scene=s,lane=name,scheduled=len(v.writes),writes=len(ids),missed=len(v.writes)-len(ids),
                                 common=len(common),sensor=sensor,file=digest(path),mono=original["mono"],rgbd=original["rgbd"],
                                 prefix_end=stop if name!="dense" else "",prefix_equal=1 if name!="dense" else "",
                                 elapsed_s={"dense":float(original["localization_s"]),"bridge":elapsed,"anchored":elapsed+more}[name]))
            method=Counter(r["method"] for r in steps)
            outcome=Counter(r["status"] for r in events)
            results=dict(scene=s,sensors=len(steps),**{k:method[k] for k in ("flow","sift","dense","retrieved","failed")},
                         **{k:outcome[k] for k in ("recovered","revised","predicted","missing")},
                         tests=sum(r["tests"] for r in events),valid=sum(r["valid"] for r in events),
                         agreed=sum(r["agreed"] for r in events),change_m=sum(r["change"] for r in events))
            publish(d,"summary",[results])
            publish(d,"inputs",rows)
            print("sealed",s,results,flush=True)
        finally:
            v.close()


def recover(s,method):
    d=ROOT/s
    row,=[q for q in read(d/"inputs.csv") if q["lane"]==method]
    path=d/(method+".npz")
    assert digest(path)==row["file"]
    with np.load(path,allow_pickle=False) as f:
        return dict(zip(f["index"].tolist(),f["poses"],strict=True)),f["common"].tolist()


def panel():
    rows,logs=[],[]
    for s in LOCK:
        d=ROOT/s
        group=read(d/"inputs.csv")
        assert tuple(r["lane"] for r in group)==LANES
        for r in group:
            cams,common=recover(s,r["lane"])
            assert len(cams)==int(r["writes"]) and set(cams)>=set(common)
            assert r["lane"]=="dense" or r["prefix_equal"]=="1"
        rows.extend(group)
        logs.extend(read(d/"summary.csv"))
    assert len(rows)==18 and len(logs)==6
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"inputs",rows)
    publish(OUT,"events",logs)


def audit():
    # Ground truth is consulted only after all six trajectories and their truncated replays are sealed.
    panel()
    rows=[]
    with cohort():
        for s in LOCK:
            v=video_for(s)
            try:
                ref=v.truth()
                for method in LANES:
                    T,common=recover(s,method)
                    anchor=next(i for i in common if i in ref)
                    world=T[anchor]@np.linalg.inv(ref[anchor])
                    for group,ids in (("common",common),("available",list(T))):
                        used=[j for j in ids if j in ref]
                        residual=np.stack([np.linalg.solve(world@ref[j],T[j]) for j in used])
                        dist=np.linalg.norm(residual[:,:3,3],axis=1)
                        angle=np.degrees(Rotation.from_matrix(residual[:,:3,:3]).magnitude())
                        rows.append(dict(scene=s,lane=method,scope=group,writes=len(ids),valid=len(used),anchor=anchor,
                                    rmse_cm=100*np.sqrt(np.mean(dist**2)),median_cm=100*np.median(dist),
                                    p90_cm=100*np.quantile(dist,.90),median_deg=np.median(angle),
                                    above_10cm=int((dist>.1).sum())))
            finally:
                v.close()
    publish(OUT,"poses",rows)
    print("rechecked",len(rows),"sensor sets",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1] in ("panel","audit"):
        {"panel":panel,"audit":audit}[sys.argv[1]]()
    else:
        assert sys.argv[1] in LOCK
        build(sys.argv[1])
