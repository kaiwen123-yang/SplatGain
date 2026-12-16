"""Intervene once on the four quota-saturating queries from s7_cross.

Change the support and the old matches independently. Recompute all subsequent
associations under the same future tracker and the original update policy.
"""
from argparse import ArgumentParser
from copy import copy
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s7_cross import compose, matches, low, pick, measures, digest


def rescue(selected, eligible, width):
    """Keep all legal IDs. Replace lost IDs with closest unused legal pixels."""
    if eligible.ndim != 1 or eligible.dtype!=bool or width<=0 or len(eligible)%width:
        raise ValueError("invalid lattice")
    if (len(np.unique(selected)) != len(selected) or eligible.sum()<len(selected)
            or np.any(selected<0) or np.any(selected>=len(eligible))):
        raise ValueError("need a legal common set of the same size")
    out = selected.copy()
    left = eligible.copy()
    left[selected] = False
    for k in np.flatnonzero(~eligible[selected]):
        r,c = divmod(int(selected[k]),width)
        ids = np.flatnonzero(left)
        distance = (ids//width-r)**2+(ids%width-c)**2
        out[k] = ids[distance.argmin()]
        left[out[k]] = False
    return np.sort(out)


def designs(before, raw, refined):
    quota = before.max_additions
    m0,m1 = matches(before,raw),matches(before,refined)
    b0,b1 = [pick(m[2],quota,0) for m in (m0,m1)]
    if len(b0)!=quota or len(b1)!=quota:
        raise ValueError("expected two saturated intervals")
    both = m0[2] & m1[2]
    c0,c1 = [rescue(b,both,refined.size[1]) for b in (b0,b1)]
    yield "raw",raw,m0,b0
    yield "placed",refined,m0,b0
    for label, m in (("old",m0),("new",m1)):
        yield label+"_c0",refined,m,c0
        yield label+"_c1",refined,m,c1
    yield "standard",refined,m1,b1
    # Current and previous hypotheses refer to one observed image, not the next frame.
    yield "repair", refined,m1,rescue(b0,m1[2],refined.size[1])
    for seed in (11,29,47):
        yield f"stable_{seed}",refined,m1,pick(m1[2],quota,seed)


def commit(before, view, match, new):
    import torch
    from splatgain.anisotropic import Gaussians
    field = compose(before,view,match,new,True)
    branch = copy(before)
    branch.field = Gaussians(**{k:torch.from_numpy(v) for k,v in field.items()})
    branch.counts = np.r_[before.counts,np.ones(len(new),np.int64)]
    branch.counts[match[0]] += 1
    branch.frames += 1
    branch.last_time = float(view.time)
    return branch


def run(a):
    import cv2
    import torch
    from experiments.s4_deadline import frames
    from splatgain.stream import RGBDStream
    from splatgain.odometry import Observation, register
    from splatgain.tiled import Tiled
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    backend = Tiled(a.device)
    with a.source.open(encoding="utf8") as f:
        records = [r for r in csv.DictReader(f) if r["operation"]=="both" and r["priority"]=="0"
                   and r["association"]==r["placement"] and int(r["selected"])==3072]
    rows = []
    for n in sorted({r["room"] for r in records}):
        seq, items, origin, factor = frames(n,a.work)
        stream = RGBDStream(stride=4,max_additions=3072)
        cv2.setRNGSeed(2407)
        forks = {}
        for t,f in enumerate(items):
            before = copy(stream.mapper)
            prev, T = stream.tracker.reference, stream.tracker.pose.copy()
            row = stream.push(f)
            if not row["committed"]:
                raise ValueError("tracking failed")
            current = low(f,np.array(row["pose"]))
            for branchset,_,_ in forks.values():
                for _,model in branchset.values():
                    model.update(current)
                if branchset["standard"][1].fingerprint!=stream.mapper.fingerprint:
                    raise ValueError("unmodified branch diverged")
            src = [r for r in records if r["room"]==n and r["frame"]==f.uid]
            if not src:
                continue
            p,_ = register(prev,Observation.from_rgbd(f.time,f.K,f.rgb,f.depth),refine=False)
            raw = low(f,T@np.linalg.inv(p))
            if len(src)!=2 or src[0]["inputs"]!=digest(f.K,f.depth,f.rgb,raw.pose,current.pose):
                raise ValueError("different input or pose")
            paths = {tag:(add,commit(before,view,match,add))
                     for tag,view,match,add in designs(before,raw,current)}
            if paths["standard"][1].fingerprint!=stream.mapper.fingerprint:
                raise ValueError("unmatched updated state")
            first = {tag:copy(model) for tag,(_,model) in paths.items()}
            forks[t//3] = (paths,first,src)
        for i,(paths,first,src) in forks.items():
            # Never score another camera, even after future re-association.
            q = seq._read(seq.queries[i],True)
            pose = np.linalg.solve(origin,q.pose)
            pose[:3,3] *= factor
            for tag,(ids,model) in paths.items():
                for clock,branch in (("arrival",first[tag]),("final",model)):
                    field = {k:v.numpy() for k,v in vars(branch.field).items()}
                    img = backend(field,q.K,pose,q.size)[0]
                    z = np.where(img[...,5]>0,img[...,5],np.inf)
                    stats, good = measures(z,img[...,:3],q)
                    if tag=="raw":
                        if clock=="arrival":
                            initial = good
                        else:
                            last = good
                    diff = good-(initial if clock=="arrival" else last)
                    if clock=="arrival" and tag in ("raw","standard"):
                        original = next(r for r in src if int(r["placement"])==int(tag=="standard"))
                        if stats["all_ok10"]!=int(original["all_ok10"]) or q.uid!=original["query"]:
                            raise ValueError("unmatched parent comparison")
                    rows.append(dict(room=n,query=q.uid,arm=tag,clock=clock,
                                     replaced=len(np.setdiff1d(ids,paths["raw"][0])),
                                     points=len(field["ids"]),state=branch.fingerprint,
                                     gain=int((diff>0).sum()),harm=int((diff<0).sum()),**stats))
        print(n,len(rows),flush=True)
    return rows


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path,default=ROOT/"work")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--source",type=Path,default=ROOT/"results/s7/cross.csv")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("new receipt required")
    rows = run(args)
    with args.output.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
