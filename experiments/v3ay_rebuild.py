"""Map eight temporal prefixes and the full sequence using the exact same images and fixed anchors."""
from contextlib import contextmanager
from unittest.mock import patch
import sys
import numpy as np
import cv2
from experiments import v3ar_rebuild as before
from experiments.v3ay_sensor import ROOT,OUT,METHODS,poses,read,publish,digest
from experiments.v3ay_pairs import FITS,seal,poses as profile
from experiments.v3ar_graph import END,known_clock,cutoff

ARMS=(*METHODS,*FITS)
RUN=ROOT/"fields"
EXISTING=before.OUT


def gauge(key,arm):
    common,reference=known_clock()
    T=poses("full",arm) if arm in METHODS else profile(key,arm)
    use=[i for i in common if i<=cutoff(key)]
    assert len(use)==(430 if key=="full" else key) and set(use)<=set(T)
    anchor=reference["sensor"][use[0]]@np.linalg.inv(T[use[0]])
    return use,anchor@np.stack([T[j] for j in use])


def panel():
    seal()
    original={r["cut"]:r for r in read(EXISTING/"fields.csv") if r["arm"]=="before"}
    rows=[]
    for k in END:
        folder=RUN/str(k)
        group=read(folder/"fields.csv")
        assert tuple(q["arm"] for q in group)==ARMS
        check=original[str(k)]
        for r in group:
            assert all(check[v]==r[v] for v in ("cut","writes","last","sensor","points","bytes"))
            source=folder/r["arm"]
            assert r["camera"]==digest(source/"gt_trajectory.csv")
            assert r["map_id"]==digest(source/"field.sg16")
        rows.extend(group)
    assert len(rows)==81
    publish(OUT,"fields",rows)
    print("sealed",len(rows),flush=True)


@contextmanager
def study():
    with patch.multiple(before,OUT=OUT,WORK=RUN,ARMS=ARMS,gauge=gauge,panel=panel):
        yield


def stage():
    with study():
        before.stage()
    original={r["cut"]:r for r in read(EXISTING/"matched_inputs.csv") if r["arm"]=="before"}
    for r in read(OUT/"matched_inputs.csv"):
        q=original[r["cut"]]
        assert all(r[k]==q[k] for k in ("sensor","writes","last"))
    print("identical RGB-D input clocks",len(END),flush=True)


def collect():
    with study():
        before.collect()
    original={r["cut"]:r for r in read(EXISTING/"cases.csv") if r["arm"]=="before"}
    rows=read(OUT/"cases.csv")
    assert sum(int(r["views"]) for r in rows)==9*(62+436)
    for r in rows:
        ref=original[r["cut"]]
        assert all(r[k]==ref[k] for k in ("views","valid","sensor","writes","bytes","r3_count","r7_count"))
    for k in END:
        base=before.WORK/str(k)/"before"/"views.csv"
        target=[(q["index"],q["valid"],q["edge"]) for q in read(base)]
        for a in ARMS:
            out=RUN/str(k)/a/"views.csv"
            assert [(q["index"],q["valid"],q["edge"]) for q in read(out)]==target
    print("checked each camera, count, clock and edge denominator against original",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    task=sys.argv[1]
    if task in ("stage","collect","panel"):
        {"stage":stage,"collect":collect,"panel":panel}[task]()
    else:
        k=sys.argv[2] if sys.argv[2]=="full" else int(sys.argv[2])
        assert k in END
        with study():
            {"build":before.build,"score":before.score}[task](k)
