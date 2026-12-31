"""Recompute 3D metrics on the files from the same eight directional clock rounds."""
from itertools import product
from statistics import mean
from math import isfinite
import argparse
from experiments.v8_check import HERE,index,table
from experiments.v8_joint_check import output
from experiments.v8_surface_check import TUM,REPEATS,GRIDS,READS,measures

ARMS=("go","vector")


def verify():
    raw=index(table(HERE/"color_surface.csv"),"scene arm rep method mm",[TUM,ARMS,REPEATS,READS,GRIDS])
    scores=index(table(HERE/"color_clock_score.csv"),"scene arm")
    original=index(table(HERE/"surface.csv"),"scene arm rep method mm")
    for (s,a,j,k,w),v in raw.items():
        ref=scores[s,a+"_"+j]
        anchor=original[s,"go","0","expected",w]
        for col in ("sse","ok10","valid","views","lost"):
            assert v[col]==ref[col]
        for col in ("integrated","ref_total","normal_ref","repeat_ref","stride"):
            assert v[col]==anchor[col]
        assert all(isfinite(float(q))and float(q)>=0. for p,q in v.items() if p not in ("scene","arm","method"))
        for side in ("ref","pred"):
            n=int(v[side+"_total"])
            assert 0<n<=int(v["integrated"])
            assert int(v[side+"_2"])<=int(v[side+"_5"])<=int(v[side+"_10"])<=n
            assert int(v["repeat_"+side+"_5"])<=int(v["repeat_"+side])<=n
            assert float(v[side+"_cap_m"])<=.3*n+1.e-6
        assert float(v["normal_sum"])<=int(v["normal_match"])<=int(v["normal_ref"])
        assert int(v["far_front"])<=int(v["repeat_front"])<=int(v["repeat_pred"])
        assert int(v["far_front"])<=int(v["pred_total"])-int(v["pred_10"])
    return {k:measures([v])for k,v in raw.items()}


def summary(raw):
    for w,m,g,a in product(GRIDS,READS,("all",*TUM),ARMS):
        v=[raw[s,a,j,m,w]for s in (TUM if g=="all"else(g,))for j in REPEATS]
        yield dict(group=g,method=m,mm=w,arm=a,maps=len(v),
                   **{name:mean(r[name]for r in v)for name in v[0]})


def effects(raw):
    for w,m,k in product(GRIDS,READS,next(iter(raw.values()))):
        v={(s,j):raw[s,"vector",j,m,w][k]-raw[s,"go",j,m,w][k]for s,j in product(TUM,REPEATS)}
        sign=-1 if k.endswith(("_mm","_per_k"))else 1
        omit=[mean(q for (t,_),q in v.items()if t!=s)for s in TUM]
        yield dict(method=m,mm=w,metric=k,delta=mean(v.values()),wins=sum(sign*q>0. for q in v.values()),
                   losses=sum(sign*q<0. for q in v.values()),omit_min=min(omit),omit_max=max(omit))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    values=verify()
    output("color_surface_summary",summary(values),args.check)
    output("color_surface_effect",effects(values),args.check)
