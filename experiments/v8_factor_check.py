"""Check same-grid calibration, physical camera support and recorded counterfactual maps."""
import argparse
from itertools import product
from math import isfinite
from statistics import mean

from experiments.v8_check import HERE,table,index
from experiments.v8_exchange_check import GROUPS,panel,score
from experiments.v8_joint_check import CASES,SEEDS,MODES,output
from experiments.v8_admit_check import METRICS
from experiments.v8_cost_check import QUALITY

KINDS=("joint","plain","outer","pool","unpaired")
CONTROLS=("geometry","photometric","wrong","muted","nobias","prior","prior_checked","stay","independent")
LABELS=("direct","direct_checked",*(f"{b}_{k}_{n}"for n,k,b in product(SEEDS,KINDS,("full","checked"))),*CONTROLS)
ALL=("separate",*LABELS)
SEED_ARMS=tuple(f"{b}_{k}"for k,b in product(KINDS,("full","checked")))
SERIES=("separate","direct","direct_checked",*SEED_ARMS,*CONTROLS)


def names(k):
    return tuple(k+"_"+n for n in SEEDS) if k in SEED_ARMS else (k,)


def verify():
    obs,groups=panel("factor_score.csv",("compact",*ALL),("compact","separate"))
    scenes=groups["public"]+groups["corridor"]
    info=index(table(HERE/"factor.csv"),"scene condition arm",[scenes,CASES,LABELS])
    truth=index(table(HERE/"factor_truth.csv"),"scene condition arm",[groups["TUM"],CASES,LABELS])
    earlier=index(table(HERE/"joint_motion_score.csv"),"scene condition arm")
    posed=index(table(HERE/"joint_motion.csv"),"scene condition arm")
    ref=index(table(HERE/"joint_truth.csv"),"scene condition arm")
    for s,c in product(scenes,CASES):
        info[s,c,"separate"]=posed[s,c,"separate"]
        if s in groups["TUM"]:
            truth[s,c,"separate"]=ref[s,c,"separate"]
        for k in ("ok10","ok2","miss","close","distant","sse","r3_hit","r7_hit"):
            assert obs[s,c,"prior"][k]==earlier[s,c,"joint_11"][k]
        for a in LABELS:
            row=info[s,c,a]
            n=int(row["cameras"])
            assert row["cameras"]==posed[s,c,"separate"]["cameras"]
            assert row["rays"]==info[s,c,"direct"]["rays"] and int(row["rays"])>0
            assert 0<=int(row["supported"])<=n
            assert 0<=float(row["source_max_m"])<.0001
            assert all(isfinite(float(row[f])) and float(row[f])>=0. for f in MODES)
            assert 0<=int(row["rejected"])<=n if "checked" in a else int(row["rejected"])==-1
            if s in groups["TUM"]:
                p=truth[s,c,a]
                assert p["pairs"]==ref[s,c,"separate"]["pairs"]
                assert all(isfinite(float(p[f])) and float(p[f])>=0. for f in METRICS)
                other={"prior":"joint_11","stay":"separate","independent":"direct"}.get(a)
                if other:
                    source=truth if other=="direct" else ref
                    assert all(abs(float(p[f])-float(source[s,c,other][f]))<1.e-8 for f in METRICS)
    return groups,obs,info,truth


def summarize(groups,obs,info,truth):
    for g,c,k in product(GROUPS,CASES,SERIES):
        seq=groups[g]
        def values(data,f):
            return mean(float(data[s,c,a][f]) for s,a in product(seq,names(k)))
        def metric(f):
            return mean(score([obs[s,c,a] for s in seq],g=="corridor",f) for a in names(k))
        yield dict(group=g,condition=c,model=k,scenes=len(seq),seeds=len(names(k)),
                   **{f:metric(f) for f in QUALITY},
                   **{f:values(info,f) for f in MODES},
                   **{f:values(truth,f) if g=="TUM" else "" for f in METRICS})


def contrast(groups,obs,info,truth):
    for c,ctrl,m in product(CASES,SERIES,(*QUALITY,*METRICS)):
        if ctrl=="full_joint":
            continue
        data=truth if m in METRICS else obs
        seq=groups["TUM" if m in METRICS else "public"]
        seeds=SEEDS[:1] if ctrl in CONTROLS else SEEDS
        def difference(s,n):
            a=ctrl+"_"+n if ctrl in SEED_ARMS else ctrl
            return float(data[s,c,"full_joint_"+n][m])-float(data[s,c,a][m])
        sites=[mean(difference(s,n)for n in seeds)for s in seq]
        trials=[mean(difference(s,n)for s in seq)for n in seeds]
        omit=[mean(sites[:i]+sites[i+1:])for i in range(len(sites))]
        yield dict(condition=c,control=ctrl,metric=m,scenes=len(sites),seeds=len(seeds),delta=mean(sites),
                   positive=sum(v>0 for v in sites),negative=sum(v<0 for v in sites),
                   min_seed=min(trials),max_seed=max(trials),omit_min=min(omit),omit_max=max(omit))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=verify()
    output("factor_summary",summarize(*data),args.check)
    output("factor_effect",contrast(*data),args.check)
