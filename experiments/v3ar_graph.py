"""Non-query, strict-prefix source graph for the moving desk test.

Feature extraction is parallel, but each prefix builds the candidate set
and checks cross-pair support only on frames up to its cutoff.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
import cv2

from experiments.v3al_motion import RUN, BASE, REAL, PERIODS, ROOT as PREV, known_clock, read, publish, digest
from experiments.eth_next import scope
from experiments.eth_data import Video, track
from experiments.eth_bridge import features, candidates
from splatgain.v3v_graph import consensus, solve
from splatgain.v3ar_support import select

ROOT = RUN/"revisit_graph"
OUT = RUN/"results/v3ar"
GRAPH = ("local", "all", "supported")
END = (*PERIODS, "full")


def cutoff(k):
    return 3930 if k == "full" else int(read(PREV/f"sensor_{k}/inputs.csv")[-1]["last"])


def pair(edge, obs):
    i,j = edge
    x,U,_ = obs[i]
    y,V,_ = obs[j]
    if min(len(U), len(V))<8:
        return None
    forward = cv2.BFMatcher().knnMatch(U, V, k=2)
    backward = cv2.BFMatcher().match(V, U)
    p = [(a.queryIdx, a.trainIdx) for a,b in forward if
         a.distance<.84*b.distance and a.distance<.75 and backward[a.trainIdx].trainIdx==a.queryIdx]
    if len(p)<7:
        return None
    a,b = np.array(p).T
    mask = consensus(x[a], y[b], np.random.default_rng([93,i,j]), near=j-i<=3)
    if mask is None:
        return None
    return i, j, x[a][mask], y[b][mask], 1. if j-i<=8 else .65


def prepare():
    start = time.monotonic()
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with scope():
        video = Video(REAL)
        try:
            prior, meta = track(video, "sensor")
            ids = list(prior)
            assert ids == video.writes and not set(ids)&set(video.queries)
            def extract(i):
                engine = cv2.SIFT_create(nfeatures=2000, contrastThreshold=.018)
                return features(video, i, engine)
            with ThreadPoolExecutor(5) as pool:
                data = list(pool.map(extract, ids))
        finally:
            video.close()
    T = np.stack([prior[i] for i in ids])
    images = np.stack([q[2] for q in data])
    index = candidates(T, images)
    rec = time.monotonic()
    print("features", len(ids), len(index), round(rec-start, 3), flush=True)
    links = []
    with ThreadPoolExecutor(6) as workers:
        for k, q in enumerate(workers.map(lambda x: pair(x, data), index)):
            if q is not None:
                links.append(q)
            if k%1000 == 999:
                print(k+1, len(links), flush=True)
    starts = np.r_[0, np.cumsum([len(x) for _,_,x,y,_ in links])]
    ends = np.array([[i,j] for i,j,*_ in links], dtype=int)
    path = ROOT/"incidences.npz"
    np.savez(path, ids=ids, T=T, images=images, starts=starts, edges=ends,
             x=np.concatenate([q[2] for q in links]), y=np.concatenate([q[3] for q in links]))
    publish(ROOT, "receipt", [dict(initial=meta["track"], sensor=meta["sensor"], writes=len(ids),
            proposed=len(index), accepted=len(links), matches=starts[-1], feature_s=rec-start,
            matching_s=time.monotonic()-rec, data=digest(path))])
    print("features verified", len(links), flush=True)


def solve_cut(k):
    root = ROOT/str(k)
    root.mkdir(exist_ok=True, parents=True)
    path = ROOT/"incidences.npz"
    row, = read(ROOT/"receipt.csv")
    assert digest(path) == row["data"]
    with np.load(path) as d:
        mask = d["ids"]<=cutoff(k)
        ids, initial, images = d["ids"][mask],d["T"][mask],d["images"][mask]
        edges, starts, x, y = d["edges"],d["starts"],d["x"],d["y"]
    allowed = set(candidates(initial, images))
    all_edges = []
    for (i,j),l,h in zip(edges, starts[:-1], starts[1:], strict=True):
        if j<len(initial):
            assert (i,j) in allowed
            all_edges.append((int(i),int(j),x[l:h],y[l:h],1. if j-i<=8 else .65))
    stable, votes = select(initial, all_edges)
    near = [q for q in all_edges if q[1]-q[0]<=8]
    trials = (near, all_edges, stable)
    records = []
    for arm, group in zip(GRAPH, trials, strict=True):
        start = time.monotonic()
        updated, stats = solve(initial, group)
        assert np.isfinite(updated).all() and np.array_equal(updated[0],initial[0])
        file = root/f"{arm}.npz"
        np.savez(file, ids=ids, T=updated)
        records.append(dict(cut=k, arm=arm, end=ids[-1], prefix=len(ids), proposed=len(allowed),
                            near=len(near), long_edges=len(group)-len(near), available=len(all_edges),
                            supported=len(stable)-len(near), **stats, solver_s=time.monotonic()-start,
                            model=digest(file)))
    publish(root, "sealed", records)
    print(k, len(ids), len(near), len(all_edges), len(stable), flush=True)


def estimates(k, a):
    if a=="before":
        with np.load(ROOT/"incidences.npz") as q:
            return {int(i):t for i,t in zip(q["ids"],q["T"],strict=True) if i<=cutoff(k)}
    with np.load(ROOT/str(k)/f"{a}.npz") as q:
        return dict(zip(q["ids"].tolist(), q["T"], strict=True))


def assess():
    # Verify every sealed graph before we ever ask for the held-out camera values.
    records = []
    for k in END:
        rows = read(ROOT/str(k)/"sealed.csv")
        assert [q["arm"] for q in rows] == list(GRAPH)
        for q in rows:
            assert q["model"] == digest(ROOT/str(k)/(q["arm"]+".npz"))
        records.extend(rows)
    common, poses = known_clock()
    observations = []
    for k in END:
        used = [i for i in common if i<=cutoff(k)]
        assert len(used) == (430 if k == "full" else k)
        for a in ("before", *GRAPH):
            prior = estimates(k, a)
            origin = prior[used[0]]@np.linalg.inv(poses["known"][used[0]])
            gt = np.stack([origin@poses["known"][j] for j in used])
            x = np.stack([prior[j] for j in used])
            residual = np.linalg.inv(gt)@x
            distance = np.linalg.norm(residual[:,:3,3],axis=1)
            angle = Rotation.from_matrix(residual[:,:3,:3]).magnitude()
            observations.append(dict(cut=k, arm=a, writes=len(prior), matched=len(used),
                        anchor_cm=100*np.sqrt(np.mean(distance**2)), tail_cm=100*np.sqrt(np.mean(distance[-32:]**2)),
                        median_deg=np.degrees(np.median(angle)), tail_deg=np.degrees(np.median(angle[-32:]))))
    publish(OUT,"graphs",records)
    publish(OUT,"poses",observations)
    publish(OUT,"source",read(ROOT/"receipt.csv"))
    print("evaluated", len(observations), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    assert __debug__
    key = sys.argv[1]
    if key in ("prepare","assess"):
        {"prepare":prepare,"assess":assess}[key]()
    else:
        k = key if key=="full" else int(key)
        assert k in END
        solve_cut(k)
