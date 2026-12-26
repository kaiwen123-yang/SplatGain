"""Smooth only left corrections of the graph. Fixed lambda=4, two diagnostic strengths."""
import json
from pathlib import Path
import os
import numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation
from experiments.v3v_poses import SOURCE, ALT, OUT, read, publish, pairs, verify_track, SCENES, digest
from splatgain.v3.tum import poses
from splatgain.v3.trajectory import evaluate

SMOOTH = SOURCE.parent / "smooth"
STRENGTHS = (.5,4.,16.)


def regularize(old, fit, indices, lam, anchor):
    if lam <= 0 or not np.all(np.diff(indices)>0) or len(indices) != len(old) or len(fit)!=len(old):
        raise ValueError("invalid time axis or weight")
    C = fit @ np.linalg.inv(old)
    rotation = Rotation.from_matrix(C[:,:3,:3]).as_rotvec()
    if np.linalg.norm(rotation,axis=1).max() >= 3.:
        raise ValueError("correction leaves the local chart")
    q = np.c_[C[:,:3,3], rotation]
    w = lam*8./np.diff(indices)
    band = np.zeros((2,len(q)))
    band[0] = 1.+np.r_[w,0.]+np.r_[0.,w]
    band[1,:-1] = -w
    c = solveh_banded(band, q, lower=True)
    P = np.broadcast_to(np.eye(4), fit.shape).copy()
    P[:,:3,3] = c[:,:3]
    P[:,:3,:3] = Rotation.from_rotvec(c[:,3:]).as_matrix()
    result = np.linalg.inv(P[anchor]) @ P @ old
    result[anchor] = old[anchor]
    return result


def generate():
    root = SMOOTH
    for sub in ("tracks","reports","maps","external","scores","output","locks","work"):
        (root/sub).mkdir(parents=True, exist_ok=True)
    if not (root/"data").exists():
        (root/"data").symlink_to(SOURCE/"data")
    assert (root/"data").samefile(SOURCE/"data")
    cases = []
    reports = []
    for s in SCENES:
        folder = root/"data"/("rgbd_dataset_freiburg"+s)
        seq,_ = pairs(folder)
        base = read(SOURCE/"tracks"/(s+".csv"))
        a = verify_track(seq,base)
        b = verify_track(seq,read(ALT/"tracks"/(s+".csv")))
        assert sorted(a)==sorted(b)
        ids = [k for k in sorted(a) if k%8==0]
        A = np.stack([a[i] for i in ids])
        B = np.stack([b[i] for i in ids])
        anchor = ids.index(8 if s.startswith("3_") else 0)
        for strength in STRENGTHS:
            C = regularize(A,B,ids,strength,anchor)
            if strength == 4.:
                by_id = dict(zip(ids,C,strict=True))
                output = []
                for row in base:
                    k = int(row["index"])
                    if k in by_id:
                        row = dict(row,T_wc=json.dumps(by_id[k].tolist(),separators=(",",":")))
                    output.append(row)
                publish(root/"tracks",s,output)
                assert verify_track(seq,output).keys() == a.keys()
                receipt = dict(scene=s,source=digest(ALT/"tracks"/(s+".csv")),
                               smooth=digest(root/"tracks"/(s+".csv")),count=len(ids))
                publish(root/"reports",s,[receipt])
                reports.append(receipt)
            cases.append((s,folder,seq,ids,C,strength))
    publish(OUT,"smooth_inputs",reports)
    # No reference time is read until all variants have been constructed.
    rows = []
    for s,folder,seq,ids,C,strength in cases:
        ref = poses(folder,[x[0] for x in seq])
        ids_ok = [j for j,i in enumerate(ids) if seq[i][0] in ref]
        p = C[ids_ok]
        truth = np.array([ref[seq[ids[j]][0]] for j in ids_ok])
        aligned = (p[0]@np.linalg.inv(truth[0]))@truth
        delta = np.linalg.norm(aligned[:,:3,3]-p[:,:3,3],axis=-1)
        rows.append(dict(scene=s,weight=strength,matched=len(p),**evaluate(p,truth),
                         anchored_p90_m=np.percentile(delta,90)))
    publish(OUT,"smooth",rows)
    for strength in STRENGTHS:
        sub = [r for r in rows if r["weight"]==strength]
        print(strength, *[np.mean([z[k] for z in sub]) for k in
                          ("ate_rmse_m","rpe_translation_rmse_m","rpe_rotation_rmse_rad","anchored_p90_m")])


if __name__ == "__main__":
    generate()
