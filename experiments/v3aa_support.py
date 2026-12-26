"""Audit the first rejected registration condition, then change sampling density only."""
import os
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import numpy as np
import cv2
import sys
from experiments import v3aa_camera as camera
from experiments.v3aa_camera import PUB,read,publish
from splatgain.v3w_direct import make_level
from experiments.v3h_render import digest

BASE = Path(os.environ["BASE"])
TARGET = BASE/"pose_density"
ESTIMATE = camera.estimate
STATS = camera.stats


def dense(rgb,z,K):
    """Same raw frames. Use half and native resolution instead of quarter and half."""
    gray = cv2.cvtColor(rgb.astype("f"),cv2.COLOR_RGB2GRAY)
    levels = []
    for scale,stride in ((2,3),(1,6)):
        x = scale//2
        k = K.copy()
        k[:2,2] -= x
        k[:2] /= scale
        grey = cv2.GaussianBlur(gray,(5,5),scale*.45)[x::scale,x::scale]
        depth = z[x::scale,x::scale]
        levels.append(make_level(grey,depth,k,stride))
    return levels


def run(n,kind):
    trials = Counter()
    quality = Counter()
    def register(a,b,T):
        record = []
        def observed(first,other,prior,review=False):
            out = STATS(first,other,prior,review)
            level = 0 if first is a[0] else 1
            if out is None:
                why = "few_source" if len(first.cells[0])<32 else "few_matches"
                label = why+str(level)
            else:
                label = "weak"+str(level) if out[2]<35 else "supported"
            record.append(label)
            return out
        with patch.object(camera,"stats",observed):
            result = ESTIMATE(a,b,T)
        label = "accepted" if result is not None else ("magnitude" if record[-1]=="supported" else record[-1])
        trials[label] += 1
        quality["first_supported"] += record[0]=="supported"
        quality["trials"] += 1
        return result
    alternate = TARGET/kind
    with patch.multiple(camera,ROOT=alternate,estimate=register,pyramid=dense if kind=="denser" else camera.pyramid):
        camera.run(n)
    folder = alternate/str(n)
    record, = read(folder/"seal.csv")
    if kind=="base":
        original, = read(camera.ROOT/f"{n}/seal.csv")
        assert all(record[k]==original[k] for k in ("single","cross","testable","alternatives"))
        with np.load(camera.ROOT/f"{n}/cameras.npz") as earlier,np.load(folder/"cameras.npz") as replay:
            assert all(np.array_equal(earlier[k],replay[k],equal_nan=True) for k in camera.VERSIONS)
    assert quality["trials"]==6*int(record["present"]) and trials["accepted"]==int(record["alternatives"])
    keys = ("few_source0","few_matches0","weak0","few_source1","few_matches1","weak1","magnitude","accepted")
    assert sum(trials[k] for k in keys)==quality["trials"]
    publish(folder,"audit",[dict(fold=n,method=kind,**dict(quality),
                **{k:trials[k] for k in keys},single=record["single"],cross=record["cross"],
                elapsed_s=record["elapsed_s"],trajectory=digest(folder/"cameras.npz"))])


if __name__=="__main__":
    if sys.argv[1]=="collect":
        rows = sum((read(TARGET/f"{mode}/{n}/audit.csv") for mode in ("base","denser") for n in (1,2,3)),[])
        assert len(rows)==6
        publish(PUB,"camera_support",rows)
    else:
        fold = int(sys.argv[1])
        for kind in ("base","denser"):
            run(fold,kind)
