"""Add intermediate, non-query camera states without adding a single map input."""
from concurrent.futures import ThreadPoolExecutor
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from experiments.v3ar_graph import (ROOT, OUT, REAL, scope, Video, track, read, publish, digest, pair,
                                    features, candidates, cutoff, END, known_clock, solve, estimates)
from experiments.eth_track import estimate
from scipy.spatial.transform import Rotation

DENSITY = ROOT/"dense"
VARIANTS = ("adjacent", "everything", "weighted")


def recover():
    start = time.monotonic()
    with scope():
        v = Video(REAL)
        try:
            base, info = track(v,"sensor")
            trajectory, log = estimate(v)
            assert not set(trajectory).intersection(v.queries)
            assert len(trajectory) == int(info["localized_nonquery"])
            assert set(base) == set(v.writes)
            delta = max(float(np.max(abs(trajectory[i]-base[i]))) for i in v.writes)
            assert delta<1.e-7
            ids = sorted(i for i in trajectory if not i%2 and i<=v.writes[-1])
            assert set(ids) >= set(v.writes)
            save = np.stack([trajectory[i] for i in ids])
        finally:
            v.close()
    DENSITY.mkdir(exist_ok=True, parents=True)
    file = DENSITY/"sensors.npz"
    np.savez(file, ids=ids, T=save)
    publish(DENSITY,"prior",[dict(frames=len(log), states=len(ids), shared=len(base), max_diff=delta,
                                   sensor=info["sensor"], parent=info["track"], path_sha=digest(file),
                                   time_s=time.monotonic()-start)])
    print("intermediate", len(ids), "delta", delta, flush=True)


def links():
    start = time.monotonic()
    file = DENSITY/"sensors.npz"
    meta, = read(DENSITY/"prior.csv")
    assert meta["path_sha"] == digest(file)
    with np.load(file) as source:
        ids, P = source["ids"], source["T"]
    assert not np.any(ids%8==4)
    with scope():
        video = Video(REAL)
        try:
            def make(i):
                return features(video, int(i), cv2.SIFT_create(nfeatures=2000, contrastThreshold=.018))
            with ThreadPoolExecutor(6) as pool:
                obs = list(pool.map(make, ids))
        finally:
            video.close()
    thumbnails = np.stack([q[2] for q in obs])
    all_pairs = candidates(P, thumbnails)
    # Preserve every original anchor-to-anchor match, including failed proposals.
    extra = [(a,b) for a,b in all_pairs if ids[a]%8!=0 or ids[b]%8!=0]
    eligible = []
    feature_time = time.monotonic()-start
    with ThreadPoolExecutor(6) as pool:
        for j,item in enumerate(pool.map(lambda e: pair(e,obs),extra)):
            if item is not None:
                eligible.append(item)
            if (j+1)%5000 == 0:
                print("dense pairs",j+1,len(extra),len(eligible),flush=True)
    path = DENSITY/"factors.npz"
    np.savez(path, ids=ids, T=P, edges=np.array([(i,j) for i,j,*_ in eligible]),
             starts=np.r_[0,np.cumsum([len(x) for i,j,x,y,w in eligible])],
             x=np.concatenate([q[2] for q in eligible]), y=np.concatenate([q[3] for q in eligible]))
    publish(DENSITY, "extra", [dict(added=len(eligible), proposed=len(extra), read_s=feature_time,
                       matching_s=time.monotonic()-start-feature_time, data=digest(path))])
    print(len(extra), len(eligible), "accepted", flush=True)


def estimate_cut(k):
    source = DENSITY/"factors.npz"
    assert digest(source) == read(DENSITY/"extra.csv")[0]["data"]
    with np.load(source) as d:
        ok = d["ids"] <= cutoff(k)
        ids, T = d["ids"][ok], d["T"][ok]
        latest = {i:j for j,i in enumerate(ids)}
        ii,jj,xx,yy = d["edges"], d["starts"], d["x"], d["y"]
    candidates_all = []
    for (i,j),l,h in zip(ii,jj[:-1],jj[1:],strict=True):
        if j<len(ids):
            candidates_all.append((int(i),int(j),xx[l:h],yy[l:h],1. if j-i<=8 else .65))
    with np.load(ROOT/"incidences.npz") as d:
        sparse, pairs, starts, x, y = d["ids"], d["edges"], d["starts"], d["x"], d["y"]
    base = []
    for (i,j),l,h in zip(pairs,starts[:-1],starts[1:],strict=True):
        if sparse[j] in latest:
            base.append((latest[sparse[i]],latest[sparse[j]],x[l:h],y[l:h],1. if j-i<=8 else .65))
    assert len(base) == int(read(ROOT/str(k)/"sealed.csv")[1]["pairs"])
    home = DENSITY/str(k)
    home.mkdir(exist_ok=True,parents=True)
    rows = []
    for key in VARIANTS:
        data = base.copy()
        for i,j,p,q,w in candidates_all:
            if key=="adjacent" and j-i>8:
                continue
            if key=="weighted":
                w *= .35 if j-i<=8 else .15
            data.append((i,j,p,q,w))
        start = time.monotonic()
        amended, stats = solve(T,data)
        path = home/f"{key}.npz"
        retain = ids%8==0
        assert np.array_equal(ids[retain], sparse[sparse<=cutoff(k)])
        np.savez(path, ids=ids[retain], T=amended[retain])
        rows.append(dict(cut=k, arm=key, old=len(base), added=len(data)-len(base), states=len(T),
                         writes=int(retain.sum()), solve_s=time.monotonic()-start, **stats, model=digest(path)))
        print(k,key,len(data),round(stats["residual_rmse"],5),flush=True)
    publish(home,"sealed",rows)


def revised(k,key):
    with np.load(DENSITY/str(k)/f"{key}.npz") as f:
        return dict(zip(f["ids"].tolist(),f["T"],strict=True))


def score():
    meta = []
    for k in END:
        directory = DENSITY/str(k)
        rows = read(directory/"sealed.csv")
        assert tuple(r["arm"] for r in rows) == VARIANTS
        for q in rows:
            assert digest(directory/(q["arm"]+".npz")) == q["model"]
        meta.extend(rows)
    common, truth = known_clock()
    summary = []
    for k in END:
        keep = [j for j in common if j<=cutoff(k)]
        before = estimates(k, "before")
        for a in VARIANTS:
            T = revised(k, a)
            assert set(T) == set(before)
            align = T[keep[0]]@np.linalg.inv(truth["known"][keep[0]])
            error = np.stack([np.linalg.solve(align@truth["known"][j],T[j]) for j in keep])
            d = np.linalg.norm(error[:,:3,3],axis=1)
            theta = np.degrees(Rotation.from_matrix(error[:,:3,:3]).magnitude())
            result = dict(cut=k, arm=a, writes=len(T), matched=len(keep), anchor_cm=100*np.sqrt(np.mean(d**2)),
                         tail_cm=100*np.sqrt(np.mean(d[-32:]**2)), median_deg=np.median(theta),
                         tail_deg=np.median(theta[-32:]))
            summary.append(result)
            print(k,a,round(result["anchor_cm"],4),round(result["tail_cm"],4),flush=True)
    publish(OUT,"dense_receipts",meta)
    publish(OUT,"dense_poses",summary)
    publish(OUT,"dense_graph",[dict(**read(DENSITY/"prior.csv")[0], **read(DENSITY/"extra.csv")[0])])


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1] in ("recover", "links", "score"):
        {"recover":recover, "links":links, "score":score}[sys.argv[1]]()
    else:
        value = sys.argv[1] if sys.argv[1] == "full" else int(sys.argv[1])
        assert value in END
        estimate_cut(value)
