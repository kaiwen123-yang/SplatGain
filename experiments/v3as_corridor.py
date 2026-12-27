"""Whole-field rewrites from fixed, non-query tangent directions. Private assets stay on D57."""
import sys
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.v3ai_corridor import (source, RUN, ROOT as PREV, write, read, digest, publish)
from splatgain.v3as_core import peak, protect, equal_area

ROOT = RUN/"protected"
OUT = RUN/"results/v3as"
ARMS = ("none", "direction", "clipped", "peak", "core", "round", "small", "wide")


def build(n):
    folder = ROOT/str(n)
    folder.mkdir(exist_ok=True,parents=True)
    parent = source(n)
    direct = PREV/f"{n}/direction/field.npz"
    info = {r["arm"]:r for r in read(PREV/f"{n}/receipts.csv")}
    assert info["none"]["field"]==digest(parent) and info["direction"]["field"]==digest(direct)
    with np.load(parent,allow_pickle=False) as p, np.load(direct,allow_pickle=False) as d:
        base = {k:p[k] for k in p.files}
        rotation, shape = d["quat"], d["log_scale"]
        assert all(np.array_equal(base[k], d[k]) for k in base if k not in ("quat","log_scale"))
    for i in range(0,len(rotation),65536):
        def normals(x):
            return Rotation.from_quat(x[i:i+65536][:,[1,2,3,0]]).as_matrix()[:,:,2]
        assert abs(normals(base["quat"])-normals(rotation)).max()<3.e-7
    initial, original = base["log_scale"],base["opacity_logit"]
    c = protect(initial,shape,original)
    circumference = equal_area(initial,c.log_scale)
    logarea = c.log_scale[:,:2].astype(float).sum(1)
    assert abs(circumference[:,:2].astype(float).sum(1)-logarea).max()<1.e-6
    rows = []
    for name in ARMS:
        q, s, a = base["quat"],initial,original
        trial = None
        if name=="none":
            path = parent
        elif name=="direction":
            path = folder/name/"field.npz"
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                path.symlink_to(direct)
            assert path.samefile(direct)
            q, s = rotation,shape
        else:
            if name=="clipped":
                q,s = rotation,c.log_scale
            elif name=="peak":
                a = c.logit
            elif name=="round":
                s,a = circumference,c.logit
            else:
                trial = c if name=="core" else protect(initial,shape,original,
                                                       radius=.5 if name=="small" else 1.5)
                q,s,a = rotation,trial.log_scale,trial.logit
            path = write(name,dict(base,quat=q,log_scale=s,opacity_logit=a),folder)
        assert path.stat().st_size==parent.stat().st_size
        with np.load(path,allow_pickle=False) as v:
            assert all(np.array_equal(v[k],r) for k,r in dict(base,quat=q,log_scale=s,opacity_logit=a).items())
        area = np.exp((s[:,:2].astype(float)-initial[:,:2]).sum(1))
        assert np.all(s[:,2]==initial[:,2]) and np.all(area<=1.)
        row = dict(fold=n,arm=name,points=len(rotation),bytes=path.stat().st_size,
                   width=int((area<1.).sum()),peaks=int((a>original).sum()),
                   mean_area=float(area.mean()),mean_peak=float(peak(a).mean()),
                   mass_ratio=float(np.mean(area*peak(a)/peak(original))),
                   radius="" if trial is None else float(trial.radius.mean()),
                   capped="" if trial is None else int(trial.capped.sum()),
                   min_slack="" if trial is None else float(trial.slack.min()),
                   inputs=info["none"]["inputs"],cameras=info["none"]["cameras"],field=digest(path))
        rows.append(row)
        print(n,name,row["width"],row["peaks"],round(row["mean_area"],5),flush=True)
    publish(folder,"receipts",rows)


def validate():
    OUT.mkdir(exist_ok=True,parents=True)
    records = []
    for n in (1,2,3):
        root = ROOT/str(n)
        rows = read(root/"receipts.csv")
        assert tuple(r["arm"] for r in rows)==ARMS
        for k in ("points","bytes","inputs","cameras"):
            assert len({r[k] for r in rows})==1
        for r in rows:
            target = source(n) if r["arm"]=="none" else root/r["arm"]/"field.npz"
            assert digest(target) == r["field"]
            records.append({k:v for k,v in r.items() if k not in ("field","inputs","cameras")})
    publish(OUT,"actions",records)
    print("verified",len(records),"files",flush=True)


def readback(arg):
    from experiments import v3ai_score as parent
    with patch.multiple(parent,ROOT=ROOT,OUT=OUT,ARMS=ARMS,validate=validate):
        if arg=="collect":
            parent.collect()
            prior = read(RUN/"results/v3ai/folds.csv")
            for r in read(OUT/"folds.csv"):
                if r["arm"] in ("none","direction"):
                    ref, = [x for x in prior if (x["fold"],x["arm"])==(r["fold"],r["arm"])]
                    for k in ("valid","ok10_pct","r3_ok10_pct","r7_three_shape_pct","net","psnr"):
                        assert abs(float(ref[k])-float(r[k]))<1.e-8
        else:
            parent.score(int(arg))


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="validate":
        validate()
    elif sys.argv[1]=="build":
        n = int(sys.argv[2])
        assert n in (1,2,3)
        build(n)
    else:
        readback(sys.argv[1])
