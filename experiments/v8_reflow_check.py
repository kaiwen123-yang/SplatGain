"""Pair dense re-integrations with their true camera donors. Preserve differences to the sparse path."""
import argparse
from itertools import product
from math import isfinite
from statistics import mean
from experiments.v8_check import HERE,index,table
from experiments.v8_factor_check import LABELS,SERIES,SEED_ARMS,SEEDS,names
from experiments.v8_joint_check import CASES,LAPS,output
from experiments.v8_exchange_check import cohorts,score
from experiments.v8_cost_check import QUALITY,TUM
from experiments.v8_ray_check import check

CAMERAS=("separate",*(k for k in LABELS if k not in ("stay","independent")))
SUBSET=("separate","direct","full_joint_11","checked_joint_11","full_unpaired_11","checked_unpaired_11")
BASE=tuple("base__"+k for k in SUBSET)
ARMS=(*CAMERAS,*BASE)
METHODS=tuple(k for k in SERIES if k not in ("stay","independent"))+BASE


def verify():
    _,all_sites=cohorts()
    groups={"TUM":all_sites["TUM"],"corridor":list(LAPS),"fr1":TUM,
            "additional":[s for s in all_sites["TUM"] if s not in TUM]}
    sites=groups["TUM"]+groups["corridor"]
    info=index(table(HERE/"reflow.csv"),"scene condition arm",[sites,CASES,ARMS])
    obs=index(table(HERE/"reflow_score.csv"),"scene condition arm",[sites,CASES,("compact",*ARMS)])
    factors=index(table(HERE/"factor_score.csv"),"scene condition arm")
    sizes=index(table(HERE/"birth_data.csv"),"scene mode")
    assert len(info)==920 and len(obs)==940
    for s,c in product(sites,CASES):
        anchor=factors[s,c,"compact"]
        entries={(s,a):{k:x for k,x in obs[s,c,a].items() if k!="condition"} for a in ("compact",*ARMS)}
        check(entries,s,("compact",*ARMS),anchor)
        for a in ARMS:
            v=info[s,c,a]
            assert v["frames"]==sizes[s,c]["source"] and v["source_cameras"]==sizes[s,c]["live"]
            assert v["width"]=="160" and int(v["size"])==148+20*(int(v["total_old"])+int(v["total_new"]))
            assert 0<=float(v["max_error"])<float("inf")
            assert int(v["groups"])<=128 and (int(v["groups"])==0)==a.startswith("base__")
            assert all(isfinite(float(x)) for k,x in v.items() if k not in ("scene","condition","arm"))
            if a in BASE:
                for k in ("source_cameras","frames","width","total_old","total_new","size"):
                    assert v[k]==info[s,c,a[6:]][k]
    return groups,obs,factors,info


def summary(groups,obs,factors,info):
    for g,c,k in product(groups,CASES,METHODS):
        seq=groups[g]
        def metric(data,m):
            return mean(score([data[s,c,a] for s in seq],g=="corridor",m)for a in names(k))
        sizes=[sum(int(info[s,c,a]["size"])for s in seq)for a in names(k)]
        yield dict(group=g,condition=c,model=k,seeds=len(names(k)),scenes=len(seq),bytes=mean(sizes),
                  **{m:metric(obs,m)for m in QUALITY},
                  sparse10=metric(factors,"ok10_pct") if k not in BASE else "",
                  sparse2=metric(factors,"ok2_pct") if k not in BASE else "")


def compare(groups,obs,factors,info):
    for g,c in product(("TUM","corridor"),CASES):
        seq=groups[g]
        for k in METHODS:
            if k=="full_joint":
                continue
            if k in BASE:
                target=k[6:]
                seeds=("11",)
            else:
                target="full_joint"
                seeds=SEEDS if k in (*SEED_ARMS,"separate","direct","direct_checked") else ("11",)
            for m in QUALITY:
                def diff(sites,n):
                    a=target+"_"+n if target in SEED_ARMS else target
                    b=k+"_"+n if k in SEED_ARMS else k
                    return score([obs[s,c,a]for s in sites],g=="corridor",m)-score([obs[s,c,b]for s in sites],g=="corridor",m)
                trials=[mean(diff([s],n)for n in seeds)for s in seq]
                by_seed=[diff(seq,n)for n in seeds]
                yield dict(group=g,condition=c,target=target,control=k,metric=m,seeds=len(seeds),delta=mean(by_seed),
                       positive=sum(x>0 for x in trials),negative=sum(x<0 for x in trials),
                       min_seed=min(by_seed),max_seed=max(by_seed),min_scene=min(trials),max_scene=max(trials))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=verify()
    output("reflow_summary",summary(*data),args.check)
    output("reflow_effect",compare(*data),args.check)
