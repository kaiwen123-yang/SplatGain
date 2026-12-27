"""Measure the depth width and background intrusion in the already reviewed public simulation."""
from pathlib import Path
import os
import sys
from statistics import mean
import numpy as np
from experiments.v3al_motion import simulated_pose,digest,read,publish
from splatgain.v3be_ruler import measure

BASE=Path(os.environ["SG_RUN"])
ROOT=BASE/"film/synthetic/move_1"
OUT=BASE/"results/v3be"
ARMS=("old","union","stable","checked_repair")


def collapse(rows):
    assert rows
    keys=("true_raster_mm","depth_matched_mm","hit_on_mm","miss_on_mm","near_side_mm","far_side_mm",
          "miss_side_mm","correct_side_mm","hit_pct")
    values={k:mean(float(q[k]) for q in rows) for k in keys}
    n=sum(int(r["rows"]) for r in rows)
    values["lines"]=n
    values.update({k+"_pct":100.*sum(int(q[k]) for q in rows)/n for k in ("axis","both_sides","three")})
    return values


def run():
    info=read(BASE/"results/reel/synthetic.csv")
    assert len(info)==8
    result=[]
    for i,r in enumerate(info):
        assert i==int(r["index"]) and r["scene"]=="move_1" and r["domain"]=="synthetic"
        path=ROOT/f"{i}.npz"
        assert digest(path)==r["capture"]
        T=simulated_pose((i+.37)/8.)
        with np.load(path,allow_pickle=False) as d:
            ref,label=d["distance"].astype("d"),d["thin"]
            for arm in ("truth",*ARMS):
                q=ref if arm=="truth" else d[arm+"_depth"].astype("d")
                rows=measure(T,q,ref,label)
                if arm=="truth":
                    assert all(r["three"]==r["rows"] and r["near_side_mm"]==0. for r in rows)
                result.extend(dict(view=i,arm=arm,parent=r["capture"],**x) for x in rows)
    summary=[dict(arm=a,width_mm=width,**collapse([q for q in result if q["width_mm"]==width and q["arm"]==a]))
             for a in ("truth",*ARMS) for width in (12,23,42)]
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"sections",result)
    publish(OUT,"ruler",summary)
    print("width checks",len(result),sum(r["rows"] for r in result),flush=True)


if __name__=="__main__":
    assert __debug__
    run()
