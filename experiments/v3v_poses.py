"""Sensor-only refit on the same successful writes. No held image or mocap read."""
from pathlib import Path
import os
import sys
import time
import json
import cv2
import torch
import numpy as np
from experiments.v3l_external import SCENES, digest, read, publish
from splatgain.v3.tum import pairs, verify_track, role
from splatgain.v3v_graph import solve, consensus

SOURCE = Path(os.environ["BASE"]) / "run"
ALT = SOURCE.parent / "aligned"
N = 896
OUT = Path(__file__).resolve().parents[1]/"results/v3v"


def features(root, packet, engine):
    meta = json.loads(packet[-1])
    rgb = cv2.imread(str(root/meta["rgb"]),cv2.IMREAD_COLOR)
    depth = cv2.imread(str(root/meta["depth"]),cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None or depth.dtype != np.uint16:
        raise ValueError("missing selected image")
    z = depth.astype("f")/5000.
    gray = cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    K = np.array(meta["K"])
    dmax = cv2.dilate(z,np.ones((3,3),np.uint8))
    dmin = cv2.erode(z,np.ones((3,3),np.uint8))
    valid = (z>=.30)&(z<=8.)&((dmax-dmin)<.04+.009*z*z)
    points, desc = engine.detectAndCompute(gray,valid.astype("u1"))
    image = cv2.resize(gray,(24,18),interpolation=cv2.INTER_AREA).astype(float).ravel()
    image -= image.mean()
    image /= max(1.,np.linalg.norm(image))
    feature = np.zeros((N,128),"f")
    xyz = np.zeros((N,3),float)
    if not len(points):
        return xyz,feature,image
    xy = np.stack([p.pt for p in points])
    # Multiple dominant orientations at the same site cannot provide duplicate votes.
    _, ids = np.unique(np.rint(xy/2.).astype(int), axis=0, return_index=True)
    ids = ids[np.argsort([-points[i].response for i in ids],kind="stable")[:N]]
    x,y = np.rint(xy[ids]).astype(int).T
    xyz[:len(ids)] = np.c_[(xy[ids]-K[:2,2])/K.diagonal()[:2],np.ones(len(ids))]*z[y,x,None]
    desc = desc[ids]
    feature[:len(ids)] = np.sqrt(desc/desc.sum(1,keepdims=True).clip(1.e-10))
    return xyz,feature,image


def candidates(T, images):
    n = len(T)
    centers = T[:,:3,3]
    lens = T[:,:3,2]
    costs = np.linalg.norm(centers[:,None]-centers[None],axis=-1) + (1.-lens@lens.T)
    distance = 1.-images@images.T
    match = set()
    for j in range(n):
        for offset in (1,2,3,5,8,13,21,34,55):
            if j>=offset:
                match.add((j-offset,j))
        for score in (costs,distance):
            accepted = []
            for i in np.argsort(score[j,:max(0,j-9)],kind="stable"):
                if all(abs(i-k)>4 for k in accepted):
                    match.add((int(i),j))
                    accepted.append(int(i))
                if len(accepted)>=6:
                    break
    return sorted(match)


def get_links(X, desc, proposed):
    """Batched mutual RootSIFT matches with independent metric verification."""
    g = torch.from_numpy(desc).to(device="cuda",dtype=torch.float16)
    k = torch.arange(N,device="cuda")
    out = []
    for start in range(0,len(proposed),24):
        batch = proposed[start:start+24]
        a,b = torch.tensor(batch,device="cuda").T
        mat = g[a] @ g[b].transpose(1,2)
        values, ix = torch.topk(mat,2,dim=2)
        best = ix[:,:,0]
        unique = torch.gather(mat.argmax(1),1,best) == k[None]
        accepted = unique & (values[:,:,0]>.72) & ((1.-values[:,:,0])<.72*(1.-values[:,:,1]))
        match = torch.where(accepted,best,-1).cpu().numpy()
        for (i,j),indices in zip(batch, match, strict=True):
            u = np.where(indices>=0)[0]
            v = indices[u]
            p, q = X[i,u],X[j,v]
            fit = consensus(p,q,np.random.default_rng([927,i,j]),near=j-i<=3)
            if fit is None:
                continue
            out.append((i,j,p[fit],q[fit],1. if j-i<=8 else .65))
    return out


def build(s, *, source=SOURCE, alt=ALT, gauge=None):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.04)
    start = time.perf_counter()
    target = alt / "tracks"
    if not (alt/"data").samefile(source/"data"):
        raise ValueError("input mismatch")
    folder = alt/"data"/("rgbd_dataset_freiburg"+s)
    original = source/"tracks"/(s+".csv")
    rows = read(original)
    seq,_ = pairs(folder)
    track = verify_track(seq,rows)
    keys = [i for i in sorted(track) if i%8==0]
    assert all(role(i,40)=="sensor" for i in keys)
    T = np.stack([track[i] for i in keys])
    sift = cv2.SIFT_create(nfeatures=2400,contrastThreshold=.018)
    x,f,im = (np.stack(t) for t in zip(*(features(folder,seq[i],sift) for i in keys),strict=True))
    feat = time.perf_counter()
    cand = candidates(T,im)
    links = get_links(x, f, cand)
    matched = time.perf_counter()
    print(s, len(keys), "candidates", len(cand), "verified", len(links),flush=True)
    path, info = solve(T,links)
    # Fix the existing sensor gauge including the delayed origin of the third family.
    k = keys.index((8 if s.startswith("3_") else 0) if gauge is None else gauge)
    path = (T[k]@np.linalg.inv(path[k]))@path
    path[k] = T[k]
    optimized = time.perf_counter()
    assert np.isfinite(path).all() and np.allclose(np.linalg.det(path[:,:3,:3]),1.)
    bykey = dict(zip(keys,path,strict=True))
    output = []
    for r in rows:
        item = r.copy()
        i = int(item["index"])
        if i in bykey:
            item["T_wc"] = json.dumps(bykey[i].tolist(),separators=(",",":"))
        output.append(item)
    assert set(verify_track(seq, output)) == set(track)
    assert all(r["index"]==z["index"] and bool(r["T_wc"])==bool(z["T_wc"]) for r,z in zip(rows, output,strict=True))
    publish(target,s,output)
    report = dict(scene=s,raw=digest(original),new=digest(target/(s+".csv")),writes=len(keys),
                  rejected=sum(1 for u in rows if int(u["index"])%8==0 and not u["T_wc"]),
                  candidates=len(cand), nonlocal_pairs=sum(j-i>10 for i,j,*_ in links),
                  **info, feature_s=feat-start, match_s=matched-feat, solve_s=optimized-matched)
    publish(alt/"reports",s,[report])
    print(report,flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        assert s in SCENES
        build(s)
