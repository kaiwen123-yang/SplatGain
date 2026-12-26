"""Post-seal diagnostics on stress cameras. No writes to any estimated path or map."""
from pathlib import Path
import os
import sys
from dataclasses import replace
import torch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.v3l_score import query_list, field, read, measured, render, publish
from experiments.v3e_paired import aggregate, compare
from experiments.v3w_data import BASE, EXTRA
from splatgain.v3.tum import pairs, verify_track, poses

OUT = Path(__file__).resolve().parents[1]/"results/v3w"


def difference(a,b):
    return np.linalg.norm(a[:,:3,3]-b[:,:3,3],axis=1), np.rad2deg(
        Rotation.from_matrix(a[:,:3,:3]@b[:,:3,:3].transpose(0,2,1)).magnitude())


def frames(s):
    root = Path("data")/("rgbd_dataset_freiburg"+s)
    seq,_ = pairs(root)
    truth = poses(root,[r[0] for r in seq])
    track = verify_track(seq,read(Path("tracks")/(s+".csv")))
    ids = [k for k in sorted(track) if k%8==0 and seq[k][0] in truth]
    a = np.stack([track[k] for k in ids])
    b = np.stack([truth[seq[k][0]] for k in ids])
    first = a[0]@np.linalg.inv(b[0])
    world = first @ b
    # Evaluation-only single transform. Do not refit scale or choose one transform per method.
    R = Rotation.from_matrix(a[:,:3,:3]@b[:,:3,:3].transpose(0,2,1)).mean().as_matrix()
    rigid = np.eye(4)
    rigid[:3,:3] = R
    rigid[:3,3] = np.median(a[:,:3,3]-b[:,:3,3]@R.T,0)
    local = a@np.linalg.inv(b)
    changes = []
    for label,cams in (("initial",world),("global",rigid@b)):
        shift,angle = difference(a,cams)
        changes.append(dict(camera=label,n=len(ids),first=ids[0],last=ids[-1],
                            pos_median_m=float(np.median(shift)),pos_p90_m=float(np.percentile(shift,90)),
                            angle_median_deg=float(np.median(angle)),angle_p90_deg=float(np.percentile(angle,90))))
    out = []
    for i,q in query_list(s):
        if q.pose is None:
            continue
        t = truth[seq[i][0]]
        idx = max(0,np.searchsorted(ids,i)-1)
        assert np.allclose(first@t,q.pose)
        gap = i-ids[idx]
        # Long gaps are visible in the table. Do not disguise a lost section by local interpolation.
        out.append((i,q,gap,dict(initial=q,global_fit=replace(q,pose=rigid@t),
                                   previous=replace(q,pose=local[idx]@t))))
    return out,changes


@torch.inference_mode()
def assess(s, run):
    root = BASE/run
    os.chdir(root)
    views,adjustments = frames(s)
    summary = []
    records = []
    for name in ("anchor","go"):
        parent = root/"external"/s if name=="go" else root/f"maps/{s}/anchor_0"
        f,sha,key,_ = field(parent,name=="go")
        old, = read(root/f"scores/{s}/{name}_0/summary.csv")
        assert (sha,key)==(old["map_sha"],old["track"])
        measures = [("original",f)]
        if name=="anchor":
            reduced = (*f[:3],f[3]*.20,*f[4:])
            measures.append(("thin",reduced))
        for energy, current in measures:
            for stage in ("initial","global_fit","previous"):
                stats = []
                for i,q,gap,obs in views:
                    _,z = render(current,obs[stage])
                    r = compare(measured(q),z,z)[0]["sg"]
                    stats.append(r)
                    records.append(dict(run=run,scene=s,method=name,opacity=energy,camera=stage,index=i,gap=gap,
                                        valid=r["valid"],good=r["ok10"],miss=r["miss"],close=r["close"],far=r["distant"]))
                metrics = aggregate(stats)
                if energy=="original" and stage=="initial":
                    assert abs(metrics["ok10_pct"]-float(old["ok10_pct"]))<1.e-7
                result = dict(run=run,scene=s,method=name,opacity=energy,camera=stage,
                            gaps_over_16=sum(gap>16 for _,_,gap,_ in views),
                            **{k:metrics[k] for k in ("views","valid","ok10_pct","mae_cm","capped_cm","close_pct","distant_pct","miss_pct")})
                summary.append(result)
                print(run,s,name,energy,stage,*[round(metrics[k],3) for k in ("ok10_pct","mae_cm","miss_pct")],flush=True)
    publish(OUT,run+"_"+s+"_gauge",summary)
    publish(OUT,run+"_"+s+"_displacement",adjustments)
    publish(BASE/"run/output",run+"_"+s+"_gauge_frames",records)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.055)
    if sys.argv[1] in EXTRA and sys.argv[2] in ("transfer","recovered"):
        assess(*sys.argv[1:3])
