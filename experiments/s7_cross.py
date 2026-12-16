"""Real one-step intervention. Cross placement, association, old fusion and births.

For each third input replay only its last update. Never substitute a reference
pose. The next held query is scored only after all hypotheses are constructed.
"""
from argparse import ArgumentParser
from copy import copy
import csv
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s7_views import measures
from experiments.s7_delivery import ROOMS
from splatgain.real.sequence import Frame, digest


def pick(free, quota, seed):
    if quota < 1 or free.ndim != 1 or free.dtype != bool:
        raise ValueError("expected 1-D candidate mask")
    available = np.flatnonzero(free)
    if len(available) <= quota:
        return available
    if not seed:
        return available[((np.arange(quota)+.5)*len(available)/quota).astype(int)]
    order = np.random.default_rng(seed).permutation(len(free))
    return np.sort(order[free[order]][:quota])


def matches(mapper, view):
    from splatgain.seedmap import _matches
    valid = (view.depth>=.12) & (view.depth<=8)
    ids, pixels = _matches(mapper.field, view, valid)
    free = valid.flatten()
    free[pixels] = False
    return ids, pixels, free


def compose(mapper, view, match, new, fuse):
    """Use the exact SeedMap update rule but take correspondences as data."""
    from splatgain.seedmap import _axes
    ids, pixels, free = match
    if len(new) and not free[new].all():
        raise ValueError("cannot add on a matched pixel")
    z, K, T = view.depth, view.K, view.pose
    valid = (z>=.12) & (z<=8)
    y,x = np.indices(z.shape)
    rays = np.stack(((x-K[0,2])/K[0,0], (y-K[1,2])/K[1,1], np.ones_like(x)), -1)
    local = rays * np.where(valid,z,0.)[...,None]
    world = local.reshape(-1,3) @ T[:3,:3].T + T[:3,3]
    colors = view.rgb.reshape(-1,3)
    axes,_ = _axes(local,valid,new,T[:3,:3])
    width = .62*z.ravel()[new]/np.sqrt(K[0,0]*K[1,1])
    n = len(mapper.counts)
    extra = dict(ids=np.arange(n,n+len(new),dtype=np.int64), center=world[new],
                 orientation=axes, log_scale=np.log(width[:,None]*[1.,1.,.18]),
                 opacity_logit=np.full(len(new),np.log(4.)), rgb=colors[new])
    out = {k: np.concatenate((a.numpy(), extra[k].astype(a.numpy().dtype)))
           for k,a in vars(mapper.field).items()}
    if fuse:
        weight = 1./(mapper.counts[ids,None]+1)
        for k, value in (("center",world),("rgb",colors)):
            out[k][ids] += weight*(value[pixels]-out[k][ids])
    return out


def low(f, pose):
    K = f.K.copy()
    K[:2,2] -= 1
    K[:2] /= 4
    return Frame(f.uid, f.time, K, pose, f.rgb[1::4,1::4], f.depth[1::4,1::4])


def hypotheses(before, raw_view, refined, expected):
    masks = [matches(before,v) for v in (raw_view, refined)]
    yield ("skip",0,0,0,0,0), {k:v.numpy() for k,v in vars(before.field).items()}
    none = np.empty(0,dtype=int)
    for seed in (0,11,29,47):
        births = [pick(m[2],before.max_additions,seed) for m in masks]
        common = len(np.intersect1d(*births))
        for assoc, (match, add) in enumerate(zip(masks,births,strict=True)):
            for place, view in enumerate((raw_view,refined)):
                cases = ("fuse","birth","both") if not seed else ("both",)
                for key in cases:
                    f = compose(before,view,match,none if key=="fuse" else add,key!="birth")
                    if seed==0 and key=="both" and assoc==place:
                        other = copy(before)
                        other.update(view)
                        for k,v in vars(other.field).items():
                            np.testing.assert_array_equal(f[k],v.numpy())
                            if place==1:
                                np.testing.assert_array_equal(f[k],getattr(expected,k).numpy())
                    yield (key,seed,assoc,place,len(add),common), f


def run(a):
    import cv2
    import torch
    from experiments.s4_deadline import frames
    from experiments.s7_sensor import unassisted_inputs
    from splatgain.stream import RGBDStream
    from splatgain.odometry import Observation,register
    from splatgain.tiled import Tiled
    from splatgain.geometry import so3_log
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    backend = Tiled(a.device)
    rows = []
    for name in ROOMS:
        if name=="bonn":
            from splatgain.real.sequence import Sequence
            items = unassisted_inputs(a.work,"identity")
            seq = Sequence(a.work/"real/bonn/sequence.json",1)
            origin, factor = np.array(seq.maps[0]["T_wc"]), 1.
            if [(f.uid,f.time) for f in items] != [(d["id"],d["timestamp"]) for d in seq.maps]:
                raise ValueError("Bonn sensor mismatch")
        else:
            seq,items,origin,factor = frames(name,a.work)
        stream = RGBDStream(stride=4,max_additions=3072)
        cv2.setRNGSeed(2407)
        for t,f in enumerate(items):
            if t%3==2:
                before = copy(stream.mapper)
                prev = stream.tracker.reference
                camera = stream.tracker.pose.copy()
            update = stream.push(f)
            if not update["committed"]:
                raise ValueError(f"lost tracking {name} {f.uid}")
            if t%3 != 2:
                continue
            obs = Observation.from_rgbd(f.time,f.K,f.rgb,f.depth)
            raw, info = register(prev,obs,refine=False)
            refined, _ = register(prev,obs,refine=True)
            if raw is None or refined is None:
                raise ValueError(f"unpaired front end {name} {f.uid}: {info}")
            p0 = camera @ np.linalg.inv(raw)
            p1 = camera @ np.linalg.inv(refined)
            np.testing.assert_array_equal(p1,np.array(update["pose"]))
            a0,a1 = low(f,p0),low(f,p1)
            m0,m1 = (matches(before,v) for v in (a0,a1))
            cases = list(hypotheses(before,a0,a1,stream.mapper.field))
            q = seq._read(seq.queries[t//3],True)
            if q.time<=f.time or sum(v.time<q.time for v in items)!=t+1:
                raise ValueError("query leak")
            pose = np.linalg.solve(origin,q.pose)
            pose[:3,3] *= factor
            meta = dict(room=name, frame=f.uid, query=q.uid, old=len(before.counts),
                        shift_mm=1000*np.linalg.norm(p1[:3,3]-p0[:3,3]),
                        rot_mrad=1000*np.linalg.norm(so3_log(p0[:3,:3].T@p1[:3,:3])),
                        raw_free=int(m0[2].sum()), refined_free=int(m1[2].sum()),
                        common_free=int((m0[2]&m1[2]).sum()),
                        inputs=digest(f.K,f.depth,f.rgb,p0,p1))
            for (key,seed,assoc,place,number,common),field in cases:
                img = backend(field,q.K,pose,q.size)[0]
                z = np.where(img[...,5]>0,img[...,5],np.inf)
                stats, good = measures(z,img[...,:3],q)
                if key=="skip":
                    prior = good
                diff = good-prior
                rows.append(dict(**meta,operation=key,priority=seed,association=assoc,
                                 placement=place,selected=number,common=common,points=len(field["ids"]),
                                 repair=int((diff>0).sum()),harm=int((diff<0).sum()),**stats))
            del cases
        print(name, len(rows),flush=True)
    return rows


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--work", type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("new receipt required")
    data = run(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
