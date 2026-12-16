"""Which target structures can the two birth bits reach? Offline S8 prefix audit.

Select on RGB-D only. No fitted correction, feedback or extra points. Re-render
with the selected births removed, keeping all original matches and other births.
Positive deltas mean *including* those points was better for correct counts.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s7_views import measures
from experiments.s8_window import center, low
from splatgain.real.metrics import _edges
from splatgain.tiled import Tiled, project

ROOMS = ("vista", "vista_new", "vista_b3", "meeting")
# Four 10x10 tiles have the same combined area as one S8 tile. Four 20x20
# tiles increase the area fourfold. Neither equal area nor count implies equal cost.
DESIGNS = ((20, 1), (10, 4), (20, 4))


def thin(rgb, depth):
    """Count narrow depth peaks and opposing RGB contrasts along x or y."""
    valid = (depth >= .12) & (depth <= 8)
    score = np.zeros_like(depth, float)
    for axis in (0, 1):
        z, color, ok, out = [np.swapaxes(a, 0, axis) for a in (depth, rgb, valid, score)]
        for d in (1, 2, 4):
            left, mid, right = np.s_[:-2*d], np.s_[d:-d], np.s_[2*d:]
            finite = ok[left] & ok[mid] & ok[right]
            peak = (np.minimum(z[left], z[right])-z[mid] > .05) & finite
            dot = ((color[mid]-color[left])*(color[mid]-color[right])).mean(axis=2)
            out[mid] += peak.astype(float) + (dot > .10**2)
    return score


def choose(view):
    """For four adaptive tiles choose one per quadrant. Ties in row-major order."""
    depth = view.depth
    if depth.shape != (120,160):
        raise ValueError("stride 4 VGA input required")
    valid = (depth >= .12) & (depth <= 8.)
    edge = _edges(depth, valid, .10).astype(float)+.10*valid
    scores = {"jump":edge, "thin":thin(view.rgb, depth)}
    h,w = depth.shape
    for side, count in DESIGNS:
        zones = [(0,0,h,w)] if count == 1 else [
            (y,x,h//2,w//2) for y in (0,h//2) for x in (0,w//2)]
        for kind in ("jump", "thin", "uniform"):
            mask = np.zeros_like(valid)
            cells = []
            for y,x,r,c in zones:
                if kind == "uniform":
                    v,u = y+(r-side)//2, x+(c-side)//2
                else:
                    a = scores[kind][y:y+r,x:x+c]
                    s = a.reshape(r//side,side,c//side,side).sum((1,3))
                    i,j = np.unravel_index(s.argmax(), s.shape)
                    v,u = y+i*side,x+j*side
                mask[v:v+side,u:u+side] = True
                cells.append((int(u),int(v)))
            if kind == "jump" and count == 1 and tuple(center(view)-10) != cells[0]:
                raise ValueError("different S8 window")
            yield kind, side, count, cells, mask


def contacts(screen, mask):
    """Per projected center and exact integer-pixel ellipse intersections.

    The 8-sigma cutoff follows tiled.cu; no depth or transmittance occlusion.
    These are opportunities for support, not proof of a visible contribution.
    """
    h,w = mask.shape
    y,x = np.where(mask)
    hit = np.zeros((len(screen), 3), bool)
    if not len(x):
        return hit
    u,v,_,a,b,c = screen[:,:6].T
    ix,iy = np.rint(u).astype(int),np.rint(v).astype(int)
    valid = (ix>=0)&(ix<w)&(iy>=0)&(iy<h)
    hit[valid,0] = mask[iy[valid],ix[valid]]
    rx,ry = 8*np.sqrt(a),8*np.sqrt(c)
    possible = (u+rx>=x.min())&(u-rx<=x.max())&(v+ry>=y.min())&(v-ry<=y.max())
    for i in np.flatnonzero(possible):
        use = (abs(x-u[i])<=rx[i]) & (abs(y-v[i])<=ry[i])
        if use.any():
            dx,dy = x[use]-u[i],y[use]-v[i]
            q = (c[i]*dx*dx-2*b[i]*dx*dy+a[i]*dy*dy)/(a[i]*c[i]-b[i]**2)
            hit[i,1:] = q.min() <= np.array([9.,64.])
    return hit


def source_mask(seq, step, name):
    """Extra same-time masks are available only in the B2/B3 metrology caches."""
    if name not in ("vista_new", "vista_b3"):
        return None
    from PIL import Image
    from experiments import b2_extra_scene, b3_extra_scene
    module = b2_extra_scene if name == "vista_new" else b3_extra_scene
    stamps = [(0,r["wallclock_iso"],None) for r in seq.info["frames"]]
    hashes = module.image_index(seq.root,stamps,False)
    rel = "data/pcd_mask/"+seq.maps[step]["wallclock_iso"]+".png"
    path = seq.file(rel.replace(":","_"))
    if sha256(path.read_bytes()).hexdigest()!=hashes[rel][1]:
        raise ValueError("unexpected source mask")
    with Image.open(path) as f:
        return np.asarray(f)[1::4,1::4] > 0


def seal(work, name):
    from experiments.s8_joint import setup, inputs
    from experiments.s8_horizon import system
    from experiments.s8_reassociate import freeze
    setup()
    items = inputs(work,name)
    stream = system()
    with (ROOT/f"results/s8/joint_{name}.csv").open(encoding="utf8") as f:
        prior = {(int(r["step"]),r["arm"]):r for r in csv.DictReader(f)
                 if r["case"]=="0" and r["arm"] in ("standard","keep")}
    sealed = []
    for step, frame in enumerate(items):
        before = copy(stream.mapper)
        data = stream.push(frame)
        if not data["committed"]:
            raise ValueError("lost track")
        if step%3 != 2:
            continue
        v = low(frame, np.asarray(data["pose"]))
        _,_,birth,group,_ = freeze(before,v)
        plans = list(choose(v))
        state = stream.mapper.fingerprint
        if state != prior[step,"standard"]["state"]:
            raise ValueError("changed S8 prefix; check OpenCV and NumPy versions")
        if not np.array_equal(plans[0][-1].ravel()[birth],group>=0):
            raise ValueError("S8 membership drift")
        field = {k:t.numpy() for k,t in vars(stream.mapper.field).items()}
        if len(birth) != len(stream.mapper.counts)-len(before.counts):
            raise ValueError("unmatched source pixels")
        sealed.append((step, frame.uid, field, state, birth, plans))
    return items, sealed, prior


def run(job):
    from experiments.s8_joint import readout
    work,name = job
    items,sealed,prior = seal(work,name)
    seq,pose = readout(work,name,items)
    backend = Tiled("cpu")
    records = []
    for packet,q in zip(sealed,seq.scoring(),strict=True):
        step,uid,field,state,birth,plans = packet
        if q.uid != prior[step,"standard"]["query"]:
            raise ValueError("different query")
        T = pose(q.pose)
        obj = q.mask & (q.depth>0)
        src = source_mask(seq,step,name)
        offset = len(field["ids"])-len(birth)
        new = {k:a[offset:] for k,a in field.items()}
        screen,_,context = project(new,q.K,T)
        keep = context[4]
        hit = np.zeros((len(birth),3),bool)
        hit[keep] = contacts(screen,obj)

        def evaluate(arm):
            image = backend(arm,q.K,T,q.size)[0]
            depth = np.where(image[...,5]>0,image[...,5],np.inf)
            return measures(depth,image[...,:3],q)

        def check(original, result):
            if any(int(original[k])!=result[k] for k in result if "sse" not in k):
                raise ValueError("changed S8 readout")

        full, good = evaluate(field)
        check(prior[step,"standard"],full)
        totals = dict(births=len(birth),q_center=int(hit[:,0].sum()),
                      q_sigma3=int(hit[:,1].sum()),q_sigma8=int(hit[:,2].sum()),
                      mask_samples=int(src.sum()) if src is not None else "",
                      mask_births=int(src.ravel()[birth].sum()) if src is not None else "")
        for kind,side,count,cells,mask in plans:
            on = mask.ravel()[birth]
            chosen = dict(births=int(on.sum()),q_center=int(hit[on,0].sum()),
                          q_sigma3=int(hit[on,1].sum()),q_sigma8=int(hit[on,2].sum()),
                          mask_samples=int((mask&src).sum()) if src is not None else "",
                          mask_births=int(src.ravel()[birth[on]].sum()) if src is not None else "")
            alive = np.ones(len(field["ids"]),bool)
            alive[offset:] = ~on
            muted, control = evaluate({k:a[alive] for k,a in field.items()})
            # Deletion leaves the same ordering of the other points.
            if kind=="jump" and count==1:
                check(prior[step,"keep"],muted)
            row = dict(room=name,step=step,uid=uid,query=q.uid,state=state,method=kind,
                       side=side,count=count,xy=" ".join(f"{x},{y}" for x,y in cells),
                       pixels=int(mask.sum()),grid=mask.size,
                       membership=sha256(birth[on].astype("<i8").tobytes()).hexdigest())
            for key in totals:
                row["all_"+key] = totals[key]
                row["selected_"+key] = chosen[key]
                # Inclusion probability is identical for every pixel under
                # uniform sampling of one aligned tile in each equal-sized zone.
                row["expected_"+key] = (totals[key]*mask.mean() if totals[key]!="" else "")
            row.update(obj_rays=full["obj_rays"],all_rays=full["all_rays"],
                       repair=int((good>control).sum()),harm=int((good<control).sum()),
                       obj_repair=int(((good>control)&obj).sum()),
                       obj_harm=int(((good<control)&obj).sum()),
                       full_sse=full["sse"],muted_sse=muted["sse"],
                       full_obj_sse=full["obj_sse"],muted_obj_sse=muted["obj_sse"])
            for key in ("all_ok10","all_ok5","all_ok2","all_near","all_miss",
                        "edge_ok10","obj_ok10","obj_ok5","obj_ok2"):
                row["delta_"+key] = full[key]-muted[key]
            records.append(row)
        print(name,q.uid,flush=True)
    return records


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,choices=range(1,5),default=1)
    a = p.parse_args()
    if a.output.exists():
        p.error("new receipt required")
    jobs = [(a.work,name) for name in ROOMS]
    if a.workers == 1:
        data = [row for job in jobs for row in run(job)]
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            data = [row for group in pool.map(run,jobs) for row in group]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,data[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
