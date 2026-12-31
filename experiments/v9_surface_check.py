"""Check full and GPU-screened geometry against the original prefetch pair identities."""
import argparse
from itertools import product
from math import isfinite
from statistics import mean

from experiments.v9_check import HERE,OLD,table,index,emit
from experiments.v8_surface_check import TUM,REPEATS,GRIDS,READS,measures
from experiments.v8_prefetch_clock_check import verify as timing,source

ARMS=("go","ahead")


def verify():
    runs,scores=timing()
    paired=tuple(j for j in REPEATS if source.screened(runs,ARMS,j))
    assert len(paired)==7
    original=index(table(OLD/"surface.csv"),"scene arm rep method mm")
    raw=index(table(HERE/"surface.csv"),"scene arm rep method mm",[TUM,ARMS,REPEATS,READS,GRIDS])
    for (s,a,j,k,w),v in raw.items():
        ref=scores[s,a+"_"+j]
        anchor=original[s,"go","0","expected",w]
        assert all(v[key]==ref[key]for key in ("sse","ok10","valid","views","lost"))
        assert all(v[key]==anchor[key]for key in ("integrated","ref_total","normal_ref","repeat_ref","stride"))
        assert all(isfinite(float(q))and float(q)>=0. for p,q in v.items()if p not in ("scene","arm","method"))
        for side in ("pred","ref"):
            n=int(v[side+"_total"])
            assert 0<n<=int(v["integrated"])
            assert int(v[side+"_2"])<=int(v[side+"_5"])<=int(v[side+"_10"])<=n
            assert int(v["repeat_"+side+"_5"])<=int(v["repeat_"+side])<=n
            assert float(v[side+"_cap_m"])<=.3*n+1.e-6
        assert float(v["normal_sum"])<=int(v["normal_match"])<=int(v["normal_ref"])
        assert int(v["far_front"])<=int(v["repeat_front"])<=int(v["repeat_pred"])
        assert int(v["far_front"])<=int(v["pred_total"])-int(v["pred_10"])
    print("surface rows",len(raw),"paired",*paired)
    return {key:measures([v])for key,v in raw.items()},paired


def summary(raw,paired):
    for group,rr in (("full",REPEATS),("paired",paired)):
        for w,m,g,a in product(GRIDS,READS,("all",*TUM),ARMS):
            r=[raw[s,a,j,m,w]for s in (TUM if g=="all"else(g,))for j in rr]
            yield dict(group=group,scene=g,method=m,mm=w,arm=a,maps=len(r),
                       **{k:mean(v[k]for v in r)for k in r[0]})


def effects(raw,paired):
    for group,rr in (("full",REPEATS),("paired",paired)):
        for w,m,k in product(GRIDS,READS,next(iter(raw.values()))):
            v={(s,j):raw[s,"ahead",j,m,w][k]-raw[s,"go",j,m,w][k]for s,j in product(TUM,rr)}
            sign=-1 if k.endswith(("_mm","_per_k"))else 1
            omit=[mean(q for (t,_),q in v.items()if t!=s)for s in TUM]
            yield dict(group=group,method=m,mm=w,metric=k,delta=mean(v.values()),
                       wins=sum(sign*q>0. for q in v.values()),losses=sum(sign*q<0. for q in v.values()),
                       omit_min=min(omit),omit_max=max(omit))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opt=p.parse_args()
    data,valid=verify()
    emit("surface_summary",summary(data,valid),opt.check)
    emit("surface_effect",effects(data,valid),opt.check)
