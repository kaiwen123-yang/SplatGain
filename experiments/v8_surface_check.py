"""Rebuild spatial scores from non-reversible scene counts, independent of any 3D library."""
import argparse
from itertools import product
from math import isfinite
from statistics import mean

from experiments.v8_check import HERE,index,table
from experiments.v8_cost_check import TUM
from experiments.v8_joint_check import LAPS,output

ARMS=("go","odds")
PRIVATE=("initial","dual","odds","polished","wide")
READS=("expected","band_ray")
GRIDS=("20","40")
REPEATS=tuple(map(str,range(8)))


def verify():
    obs=index(table(HERE/"surface.csv"),"scene arm rep method mm")
    assert set(obs)==(set(product(TUM,ARMS,REPEATS,READS,GRIDS))|
                      set(product(LAPS,PRIVATE,("0",),READS,GRIDS)))
    source=index(table(HERE/"validation_score.csv"),"scene arm")
    process=index(table(HERE/"validation.csv"),"scene arm rep",[TUM,ARMS,REPEATS])
    clean=tuple(j for j in REPEATS if all(int(process[s,k,j][m])==0
                  for s,k,m in product(TUM,ARMS,("unknown","foreign"))))
    assert len(clean)==5
    refs=index(table(HERE/"ray_panel.csv"),"scene arm")
    protected=index(table(HERE/"residual_score.csv"),"scene arm")
    wide={("lap"+r["fold"]):r for r in table(HERE/"rangefit_quality.csv")
          if r["method"]=="wide" and r["camera"]=="x1" and r["arm"]=="extra2304_mix_rgb" and r["band"]=="all"}
    for (s,k,j,method,mm),row in obs.items():
        if s in TUM:
            orig=source[s,k+"_"+j]
        elif k=="wide":
            orig=wide[s]
        elif k=="odds":
            orig=protected[s,"odds_11"]
        else:
            orig=refs[s,{"initial":"map","dual":"separate","polished":"small2304"}[k]]
        for col in ("sse","ok10","valid","views","lost"):
            assert row[col]==orig[col]
        assert int(row["stride"])==(2 if s in TUM else 4)
        for col in ("integrated","ref_total","normal_ref","repeat_ref"):
            assert row[col]==obs[s,"odds","0","expected",mm][col]
        assert all(isfinite(float(v)) and float(v)>=0 for t,v in row.items() if t not in ("scene","arm","method"))
        for a in ("pred","ref"):
            n=int(row[a+"_total"])
            assert 0<n<=int(row["integrated"])<=int(row["valid"])
            assert int(row[a+"_2"])<=int(row[a+"_5"])<=int(row[a+"_10"])<=n
            assert int(row["repeat_"+a+"_5"])<=int(row["repeat_"+a])<=n
            assert int(row["repeat_"+a+"_5"])<=int(row[a+"_5"])
            assert float(row[a+"_cap_m"])<.3*n+1.e-6
        assert int(row["far_front"])<=int(row["repeat_front"])<=int(row["repeat_pred"])
        assert int(row["far_front"])<=int(row["pred_total"])-int(row["pred_10"])
        assert float(row["normal_sum"])<=int(row["normal_match"])<=int(row["normal_ref"])<=int(row["ref_total"])
    return obs,clean


def measures(rows):
    def total(k):
        return sum(float(r[k]) for r in rows)
    result={}
    for t in ("2","5","10"):
        p=100*total("pred_"+t)/total("pred_total")
        r=100*total("ref_"+t)/total("ref_total")
        result.update({"precision"+t:p,"recall"+t:r,"f"+t:2*p*r/(p+r) if p+r else 0.})
    result.update(pred_mm=1000*total("pred_cap_m")/total("pred_total"),
                  ref_mm=1000*total("ref_cap_m")/total("ref_total"),
                  normal=total("normal_sum")/total("normal_ref"),
                  normal_coverage=100*total("normal_match")/total("normal_ref"),
                  repeat_precision5=100*total("repeat_pred_5")/total("repeat_pred"),
                  repeat_recall5=100*total("repeat_ref_5")/total("repeat_ref"),
                  front_per_k=1000*total("repeat_front")/total("ref_total"),
                  far_front_per_k=1000*total("far_front")/total("ref_total"))
    return result


def summary(obs,clean):
    for grid,method in product(GRIDS,READS):
        for group,scenes,js in (("all",TUM,REPEATS),("uncontended",TUM,clean),*((s,(s,),REPEATS) for s in TUM)):
            for a in ARMS:
                v=[measures([obs[s,a,j,method,grid]]) for s,j in product(scenes,js)]
                yield dict(group=group,method=method,mm=grid,arm=a,maps=len(v),
                           **{f:mean(q[f] for q in v) for f in v[0]})
        for a in PRIVATE:
            v=[obs[s,a,"0",method,grid] for s in LAPS]
            yield dict(group="corridor",method=method,mm=grid,arm=a,maps=len(v),**measures(v))


def compare(obs,clean):
    for grid,method in product(GRIDS,READS):
        for group,js in (("all",REPEATS),("uncontended",clean)):
            values={(s,j,k):measures([obs[s,k,j,method,grid]]) for s,j,k in product(TUM,js,ARMS)}
            for key in next(iter(values.values())):
                changes={(s,j):values[s,j,"odds"][key]-values[s,j,"go"][key] for s,j in product(TUM,js)}
                sign=-1 if key.endswith(("_mm","_per_k")) else 1
                omit=[mean(v for (s,_),v in changes.items() if s!=k) for k in TUM]
                yield dict(group=group,method=method,mm=grid,metric=key,pairs=len(changes),
                     delta=mean(changes.values()),wins=sum(v*sign>0 for v in changes.values()),
                     losses=sum(v*sign<0 for v in changes.values()),minimum=min(changes.values()),
                     maximum=max(changes.values()),omit_min=min(omit),omit_max=max(omit))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opts=p.parse_args()
    data=verify()
    output("surface_summary",summary(*data),opts.check)
    output("surface_effect",compare(*data),opts.check)
