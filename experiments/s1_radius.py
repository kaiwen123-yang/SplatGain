"""Change birth radii inside the closed mapping loop. No query-driven selection."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s1_scale_replay import scaled
from experiments.s1_video_audit import CLIPS
from splatgain.real.sequence import Sequence
from splatgain.real.render import Renderer
from splatgain.real.mapping import Config, State, propose, apply_action
from splatgain.real.metrics import _edges
from splatgain.decision import transitions


def edge_mask(z):
    valid = (z>=.12) & (z<=8.)
    field = np.where(valid,z,0.)
    maximum = np.lib.stride_tricks.sliding_window_view(np.pad(field,1),(3,3)).max((2,3))
    return valid & (maximum>z+.10)


def edit(action, mode, z, rng):
    if mode=="base":
        return 0
    edges = edge_mask(z).ravel()
    count = 0
    for name, ids in (("base",action["base_pixels"]),
                      ("extra",action["peak_pixels"][:len(action["extra"])])):
        if not len(ids):
            continue
        selected = edges[ids]
        if mode=="uniform":
            selected = np.ones(len(ids),bool)
        elif mode.startswith("random"):
            selected = rng.permutation(selected)
        elif mode!="edge":
            raise ValueError(mode)
        action[name][selected,3] *= .8
        count += int(selected.sum())
    return count


def mapping(frames, mode, render):
    cfg = Config()
    rng = np.random.default_rng(int(mode.split("_")[1]) if "_" in mode else 0)
    m = State.empty()
    prefixes, counts, ms = [], [], []
    for i,f in enumerate(frames):
        start = time.perf_counter_ns()
        a = propose(m,f,cfg,render)
        changed = edit(a,mode,f.depth,rng)
        m = apply_action(m,a,f,cfg,render)
        ms.append((time.perf_counter_ns()-start)/1.e6)
        counts.append([len(a["base"]),len(a["extra"]),changed])
        if i%3==2:
            prefixes.append(m)
    return prefixes, dict(events=counts, hash=m.fingerprint, points=len(m.points),
                          core_ms=sum(ms), p95_ms=float(np.percentile(ms,95)))


def run(root,name):
    seq = Sequence(root/CLIPS[name]/"sequence.json",4)
    frames = seq.mapping()
    origin = frames[0].pose[:3,3]
    if name!="bonn":
        frames = [scaled(f,origin) for f in frames]
    render = Renderer("cpu")
    versions = ("base","edge","uniform","random_11","random_29","random_47")
    branches, stats = {}, {}
    for mode in versions:
        branches[mode],stats[mode] = mapping(frames,mode,render)
    if name=="bonn":
        path = ROOT/"results/b3/quality.json"
        target = json.loads(path.read_text())["bonn"]["b1"]["final"]
    else:
        path = ROOT/"results/s1/scale_replay.json"
        target = json.loads(path.read_text())["clips"][name]["scale0256"]["final_hash"]["b1"]
    if target!=stats["base"]["hash"]:
        raise ValueError("baseline mismatch")
    queries = seq.scoring()
    if name!="bonn":
        queries = [scaled(f,origin) for f in queries]
    for i,q in enumerate(queries):
        if sum(f.time<q.time for f in frames)!=3*(i+1):
            raise ValueError("query timing changed")
    for clock in ("prefix","final"):
        for mode in versions:
            stats[mode][clock] = dict(views=[])
        for i,q in enumerate(queries):
            valid = q.depth>0
            masks = {"full":valid,"edge":valid & _edges(q.depth,valid,.10)}
            if q.mask is not None:
                masks["object"] = q.mask & valid
            for mode in versions:
                m = branches[mode][i if clock=="prefix" else -1]
                im = render(m.points,q.K,q.pose,q.size)[0]
                z = im[...,4]
                if mode=="base":
                    old = z
                row = dict(uid=q.uid, mse=float(np.mean((im[...,:3]-q.rgb)**2,dtype=float)))
                for region,mask in masks.items():
                    for cm in (10,5):
                        matrix = transitions(old[mask],z[mask],q.depth[mask],cm/100) if mask.any() else np.zeros((4,4),int)
                        row[f"{region}_{cm}"] = matrix.tolist()
                stats[mode][clock]["views"].append(row)
        for mode in versions:
            rec = stats[mode][clock]
            rows = rec["views"]
            rec["psnr"] = float(-10*np.log10(np.mean([r["mse"] for r in rows])))
            for key in rows[0]:
                if key in ("uid","mse"):
                    continue
                a = np.sum([r[key] for r in rows],axis=0)
                rec[key] = dict(states=a.sum(0).tolist(), delta=(a.sum(0)-a.sum(1)).tolist(),
                                gain=int(a[:,1].sum()-a[1,1]), harm=int(a[1,:].sum()-a[1,1]))
    print(name,{k:(v["points"],v["prefix"]["full_10"]["delta"],v["final"]["full_10"]["delta"],
                   round(v["prefix"]["psnr"],2)) for k,v in stats.items()},flush=True)
    return dict(sha=seq.sha, scale=1. if name=="bonn" else .256, modes=stats)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh file")
    data = dict(scope="Post-hoc development only, B1 continuous CPU. Matrices base to intervention.",
                states=["near","correct","far","miss"], events=["base","extra","shrunk"],
                clips={key:run(args.root,key) for key in CLIPS})
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("x",encoding="utf8",newline="") as out:
        json.dump(data,out,separators=(",",":"),allow_nan=False)
        out.write("\n")
