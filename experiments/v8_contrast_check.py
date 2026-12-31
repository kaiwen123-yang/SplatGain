"""Paired, seed-matched tests on delivered updates. Scenes are the averaging units."""
import argparse
from itertools import product
from math import log10,isfinite
from statistics import mean
from experiments.v8_check import HERE,index,table
from experiments.v8_contrast_fit_check import SEEDS,KINDS
from experiments.v8_joint_check import output

ARMS=("parent",*KINDS,"nobias","transpose","mute","misplace","newonly","oldonly")
NAMES=("separate",*(k+"_"+n for k in ARMS for n in SEEDS))
METRICS=("ok10_pct","ok2_pct","close_pct","miss_pct","distant_pct","edge10_pct","psnr","ssim","lpips","r3","r7")
LOWER=("close_pct","miss_pct","distant_pct","lpips")


def verify():
    ref=index(table(HERE/"residual_score.csv"),"scene arm")
    scenes=tuple(s for s,k in ref if k=="compact")
    assert len(scenes)==25
    controls=table(HERE/"contrast_write.csv")
    edits=index(controls,"scene arm",[scenes,NAMES])
    rows=index(table(HERE/"contrast_score.csv"),"scene arm",[scenes,("compact",*NAMES)])
    for (s,k),v in rows.items():
        assert all(isfinite(float(u))for a,u in v.items() if a not in ("scene","arm"))
        for f in ("views","valid","lost","channels","edge","r3_n","r7_n","obj3_n","obj7_n"):
            assert v[f]==ref[s,"compact"][f]
        assert int(v["valid"])==sum(int(v[q])for q in ("ok10","miss","close","distant"))
        assert abs(10*log10(int(v["channels"])*255**2/int(v["sse"]))-float(v["psnr"]))<1.e-8
        for t in METRICS[:6]:
            denom=v["edge"] if t=="edge10_pct" else v["valid"]
            assert abs(float(v[t])-100*int(v[t[:-4]])/int(denom))<1.e-7
        for t in ("r3","r7"):
            assert 0<=int(v[t+"_hit"])<=int(v[t+"_n"])
        if k in ("separate","compact"):
            assert all(v[a]==ref[s,k][a] for a in ("ok10","ok2","close","distant","miss","sse","r3_hit","r7_hit"))
        if k=="compact":
            continue
        assert int(v["ok10"])-int(rows[s,"separate"]["ok10"])==int(v["vs_fix"])-int(v["vs_break"])
        q=edits[s,k]
        assert int(q["calls"])==(0 if k=="separate"else 2*int(q["groups"]))
        assert q["size"]==edits[s,"separate"]["size"]and int(q["over_limit"])==0
        assert 0.<=float(q["max_error"])<=.001 and 0<=int(q["extended"])<=int(q["retried"])<=int(q["calls"])
        if k.startswith(("newonly_","oldonly_")):
            side="old" if k.startswith("newonly_") else "new"
            assert all(q[side+"_"+x]=="0"for x in ("moved","shape","rgb"))
    print("calls",*(sum(int(v[k])for v in controls)for k in ("calls","retried","extended")))
    return rows,scenes


def units(scenes):
    public=[s for s in scenes if not s.startswith("lap")]
    laps=[s for s in scenes if s.startswith("lap")]
    assert len(public)==22 and len(laps)==3
    return {"public":public,"fr1":[s for s in public if s.startswith("1_")],"corridor":laps}


def local(rows,s,a,seed):
    return rows[s,a if a in ("compact","separate")else a+"_"+seed]


def metric(r,t):
    if t in ("r3","r7"):
        n=int(r[t+"_n"])
        return 100*int(r[t+"_hit"])/n if n else None
    return float(r[t])


def aggregate(rows,scenes):
    for (group,sites),a,seed in product(units(scenes).items(),("compact","separate",*ARMS),("all",*SEEDS)):
        if a in ("compact","separate")and seed!="all":
            continue
        seeds=SEEDS if seed=="all"and a not in ("compact","separate")else (seed,)
        data=[local(rows,s,a,n)for s in sites for n in seeds]
        meta=dict(group=group,arm=a,seed=seed,segments=len(sites),seeds=len(seeds))
        for k in METRICS:
            value=[v for x in data if (v:=metric(x,k)) is not None]
            meta[k]=mean(value)if value else ""
        for k in ("valid","ok10","ok2","close","miss","r3_n","r3_hit","r7_n","r7_hit","vs_fix","vs_break"):
            meta["total_"+k]=sum(int(x[k])for x in data)
        yield meta


def effects(rows,scenes):
    for (group,sites),arm,t in product(units(scenes).items(),("separate",*(a for a in ARMS if a!="signed")),METRICS):
        differences={}
        for s in sites:
            for n in SEEDS:
                x,y=metric(local(rows,s,"signed",n),t),metric(local(rows,s,arm,n),t)
                if x is not None:
                    assert y is not None
                    differences[s,n]=x-y
        if not differences:
            continue
        observed=[s for s in sites if (s,SEEDS[0])in differences]
        d=[mean(differences[s,n]for n in SEEDS)for s in observed]
        omit=[mean(d[:j]+d[j+1:])for j in range(len(d))]if len(d)>1 else d
        repeat=[mean(differences[s,n]for s in observed)for n in SEEDS]
        direction=-1 if t in LOWER else 1
        yield dict(group=group,reference=arm,metric=t,segments=len(d),delta=mean(d),
                   wins=sum(v*direction>0. for v in d),losses=sum(v*direction<0. for v in d),
                   low=min(d),high=max(d),omit_low=min(omit),omit_high=max(omit),
                   seed_low=min(repeat),seed_high=max(repeat))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opts=p.parse_args()
    values=verify()
    output("contrast_summary",aggregate(*values),opts.check)
    output("contrast_effect",effects(*values),opts.check)
