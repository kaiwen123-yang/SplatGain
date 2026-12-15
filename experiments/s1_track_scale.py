"""Post-hoc sensitivity to supplied translation scale. Never rescale odometry."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from s1_track import ROOT, CLIPS, Sequence, estimate, build, errors, evaluate, digest


def scale_about_first(poses, factor):
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("translation scale must be positive")
    origin = poses[0][:3,3]
    out = []
    for T in poses:
        v = T.copy()
        v[:3,3] = origin + (T[:3,3]-origin)*factor
        out.append(v)
    return out


def scale_test(poses, refs):
    """Fit a single slope on adjacent camera displacements, first-frame gauge."""
    ratios, a, b = [], [], []
    for p,q,u,v in zip(poses[:-1],poses[1:],refs[:-1],refs[1:],strict=True):
        if p is None or q is None:
            continue
        x = (np.linalg.inv(q)@p)[:3,3]
        y = (np.linalg.inv(v)@u)[:3,3]
        if y@y<1.e-10:
            continue
        ratios.append(float((x@y)/(y@y)))
        a.append(x)
        b.append(y)
    if not ratios:
        raise ValueError("no valid relative translations")
    return dict(n=len(ratios), ratios=ratios, quantiles=np.quantile(ratios,[.1,.5,.9]).tolist(),
                slope=float(np.sum(np.multiply(a,b))/np.sum(np.square(b))),
                median_mm={str(k):float(1000*np.median(np.linalg.norm(np.subtract(
                    a,np.multiply(b,k)),axis=1))) for k in (1.,.25,.256)})


def run(path, record):
    full = Sequence(path,1).mapping()
    if [digest(f.K,f.rgb,f.depth) for f in full]!=record["input_digests"]:
        raise ValueError("tracking inputs changed")
    est = {k:estimate(full,k=="joint")[0] for k in ("pnp","joint")}
    for key,tr in est.items():
        if digest(*[t for t in tr if t is not None])!=record["trajectory_hash"][key]:
            raise ValueError("tracking changed, rerun the original control on this backend")
    base = np.linalg.inv(full[0].pose)
    ref = [base@f.pose for f in full]
    ref[0] = np.eye(4)
    del full
    # Do not use held-out images to select a scale. Repeat the same .256 intervention
    # in the negative-control scene, including the scoring cameras.
    result = {"map_only":{k:scale_test(v,ref) for k,v in est.items()}}
    traj = scale_about_first(ref,.256)
    result["rms_vs_0256"] = {k:errors(v,traj) for k,v in est.items()}
    seq = Sequence(path,16)
    if seq.sha!=record["sequence"]:
        raise ValueError("manifest changed")
    raw = seq.mapping()
    maps = {k:build(raw,v) for k,v in dict(est,given=traj).items()}
    for key in est:
        if [m.fingerprint for m in maps[key]]!=record["map_hashes"][key]:
            raise ValueError("odometry map changed")
    queries = seq.scoring()
    qposes = scale_about_first([ref[0]]+[base@q.pose for q in queries], .256)[1:]
    scaled = [replace(q,pose=p) for q,p in zip(queries,qposes,strict=True)]
    result["queries"],result["summary"] = evaluate(maps,est,traj,scaled)
    result["given_hashes"] = [m.fingerprint for m in maps["given"]]
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"work")
    p.add_argument("--control",type=Path,default=ROOT/"results/s1/tracking.json")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    control = json.loads(args.control.read_text(encoding="utf8"))
    result = dict(scope="Post-hoc .256 translation sensitivity. Poses for map evaluation and given arm only.",
                  cv2=cv2.__version__, numpy=np.__version__, torch=str(torch.__version__), clips={})
    for key,folder in CLIPS.items():
        v = result["clips"][key] = run(args.root/folder/"sequence.json",control["clips"][key])
        print(key,v["map_only"]["pnp"]["quantiles"],v["rms_vs_0256"]["joint"],
              {k:round(x["correct_pct"],2) for k,x in v["summary"].items()},flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
