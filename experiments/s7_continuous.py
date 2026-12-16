"""Check repeated candidate refresh with original tracking and no shape model."""
from argparse import ArgumentParser
from copy import copy
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s7_refresh import rescue, pick, commit, matches, low, measures
from experiments.s7_delivery import ROOMS


def choose(mask, coarse_mask, width, quota, method):
    """Use the refined budget even if the earlier pose had fewer candidates."""
    default = pick(mask, quota, 0)
    if len(default) < quota or method=="standard":
        return default
    if method=="repair":
        if coarse_mask is None or coarse_mask.sum()<quota:
            return default
        return rescue(pick(coarse_mask, quota, 0), mask, width)
    if method in ("stable_11","stable_29","stable_47"):
        return pick(mask, quota, int(method.split("_")[-1]))
    raise ValueError("unknown candidate selector")


def run(a):
    import cv2
    import torch
    from experiments.s4_deadline import frames
    from experiments.s7_sensor import unassisted_inputs
    from splatgain.real.sequence import Sequence
    from splatgain.stream import RGBDStream
    from splatgain.odometry import Observation,register
    from splatgain.tiled import Tiled

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    backend = Tiled(a.device)
    rows = []
    for room in ROOMS:
        if room=="bonn":
            items = unassisted_inputs(a.work,"identity")
        else:
            seq,items,origin,factor = frames(room,a.work)
        stream = RGBDStream(stride=4,max_additions=3072)
        modes = ("standard","repair","stable_11","stable_29","stable_47")
        snapshots = {k:[] for k in modes}
        counts = {k:np.zeros(4,int) for k in modes}
        cv2.setRNGSeed(2407)
        for t,f in enumerate(items):
            prev, T = stream.tracker.reference, stream.tracker.pose.copy()
            update = stream.push(f)
            if not update["committed"]:
                raise ValueError("tracking failed")
            if t==0:
                branches = {k:copy(stream.mapper) for k in modes}
                continue
            p,_ = register(prev,Observation.from_rgbd(f.time,f.K,f.rgb,f.depth),refine=False)
            coarse = None if p is None else low(f,T@np.linalg.inv(p))
            view = low(f,np.array(update["pose"]))
            for k,model in branches.items():
                match = matches(model,view)
                free = match[2]
                mask = None
                quota = model.max_additions
                if k=="repair" and free.sum()>quota and coarse is not None:
                    mask = matches(model,coarse)[2]
                add = choose(free,mask,view.size[1],quota,k)
                original = pick(free,quota,0)
                if len(original)!=len(add) or not free[add].all():
                    raise ValueError("quota or legality changed")
                branches[k] = commit(model,view,match,add)
                swaps = len(np.setdiff1d(add,original,assume_unique=True))
                counts[k] += [free.sum()>quota, swaps>0, swaps,
                              k=="repair" and free.sum()>quota and (mask is None or mask.sum()<quota)]
                if k=="standard" and branches[k].fingerprint != stream.mapper.fingerprint:
                    raise ValueError("baseline mismatch")
                if t%3==2:
                    snapshots[k].append(branches[k])
        if room=="bonn":
            seq = Sequence(a.work/"real/bonn/sequence.json",1)
            origin, factor = np.asarray(seq.maps[0]["T_wc"]), 1.
        for i,q in enumerate(seq.scoring()):
            if sum(f.time<q.time for f in items)!=3*i+3:
                raise ValueError("different query")
            pose = np.linalg.solve(origin,q.pose)
            pose[:3,3] *= factor
            for clock,j in (("arrival",i),("final",-1)):
                cache = {}
                for k in modes:
                    model = snapshots[k][j]
                    stamp = model.fingerprint
                    if stamp not in cache:
                        field = {h:x.numpy() for h,x in vars(model.field).items()}
                        img = backend(field,q.K,pose,q.size)[0]
                        z = np.where(img[...,5]>0,img[...,5],np.inf)
                        cache[stamp] = measures(z,img[...,:3],q)
                    stats,good = cache[stamp]
                    if k=="standard":
                        anchor = good
                    diff = good-anchor
                    capped, changed, swaps, fallback = counts[k]
                    rows.append(dict(room=room,query=q.uid,clock=clock,arm=k,
                                     clip_capped=capped,clip_changed=changed,clip_swaps=swaps,
                                     clip_fallback=fallback,points=len(model.counts),state=stamp,
                                     gain=int((diff>0).sum()),harm=int((diff<0).sum()),**stats))
        print(room,len(rows),counts["repair"],flush=True)
    return rows


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("new receipt required")
    rows = run(a)
    with a.output.open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
