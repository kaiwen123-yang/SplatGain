"""Recount native forward agreement on the five K controls, including every non-tied reversal."""
import argparse
import os
import math
from pathlib import Path
from statistics import mean
from experiments.v7_protocol import PLACE
from experiments.v7_aperture_check import NAMES,VARIANTS
from experiments.v7_results import read,sha,verify_group,PUBLIC


def check(d,root,j=11,engine="forward"):
    key=f"k_{engine}_{j}"
    data=read(d/(key+".csv"))
    pack=read(d/f"k_native_export_{j}.csv")
    records=read(d/f"aperture_fit_{j}_models.csv")
    assert len(data)==5*36 and len(pack)==len(records)==5
    assert len({q["size"]for q in pack})==1
    if root:
        verify_group(root,key,5)
        assert data==[r for a in NAMES for r in read(d/f"{key}_{a}.csv")]
    for k,p,q in zip(NAMES,pack,records,strict=True):
        assert p["kind"]==q["kind"]==k and int(p["seed"])==j
        assert p["model"]==q["weights"]and p["parameters"]==q["parameters"]
        if root:
            path=root/"k_native"/f"{k}_{j}.sgk"
            assert sha(path)==p["file"]and path.stat().st_size==int(p["size"])
        rows=[r for r in data if r["kind"]==k]
        assert [(r["scene"],r["variant"],int(r["frame"]))for r in rows]==[(s,v,i)for s in PLACE for v in VARIANTS for i in (1,7,14)]
        for r in rows:
            assert int(r["sites"])==2048 and int(r["seed"])==j
            assert int(r["working_bytes"])>=int(p["size"])-88
            for name in ("layer","cause"):
                assert 0<=int(r[name+"_clear"])<=int(r[name+"_different"])<=2048
                assert 0<=float(r[name+"_probability"])<=1.
            for name in ("prior","updated","decisions","old","birth","pose"):
                assert 0<=float(r[name+"_mean"])<=float(r[name+"_max"])and math.isfinite(float(r[name+"_max"]))
        print(k,sum(int(r["sites"])for r in rows),*[sum(int(r[g+"_"+m])for r in rows)
              for g in ("layer","cause")for m in ("different","clear")],
              *[max(float(r[z])for r in rows)for z in ("layer_probability","cause_probability","pose_max")],
              mean(float(r["decisions_mean"])for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
