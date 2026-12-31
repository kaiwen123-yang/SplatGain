"""Audit displacement bounds, per-layer head movement and same-weight interventions."""
import argparse
from itertools import product
from math import isfinite,sqrt
from statistics import mean

from experiments.v8_check import HERE,index,table
from experiments.v8_cost_check import QUALITY
from experiments.v8_ray_check import SEEDS,check
from experiments.v8_exchange_check import GROUPS,cohorts,score
from experiments.v8_joint_check import output

KINDS=("live","zero","reverse","shift","four","sixteen","none")
NAMES=tuple(k+"_"+n for n,k in product(SEEDS,KINDS))
LAYERS=("4","5","6")


def validate():
    sites,groups=cohorts()
    names=("compact","separate",*NAMES)
    stats=index(table(HERE/"attention_rows.csv"),"scene seed stage",[sites,SEEDS,LAYERS])
    made=index(table(HERE/"attention.csv"),"scene arm",[sites,NAMES])
    obs=index(table(HERE/"attention_score.csv"),"scene arm",[sites,names])
    control=index(table(HERE/"residual_score.csv"),"scene arm")
    for s in sites:
        current={x:y for x,y in obs.items() if x[0]==s}
        check(current,s,names,control[s,"compact"])
        for n in SEEDS:
            live=made[s,"live_"+n]
            assert int(live["previous_new"])==int(live["previous_old"])==0
            if int(live["prior_new"])+int(live["prior_old"])==0:
                assert all(obs[s,"live_"+n][k]==control[s,"odds_"+n][k] for k in
                           ("sse","ok2","ok10","miss","distant","close","r3_hit","r7_hit"))
            for b in LAYERS:
                v=stats[s,n,b]
                assert all(isfinite(float(x))for key,x in v.items()if key!="scene")
                assert int(v["rows"])==int(live["groups"])*12*64
                assert int(v["elements"])==64*int(v["rows"])
                assert 0<=float(v["sum_tv"])<=float(v["sum_bound"])+2.e-6*int(v["rows"])
                assert float(v["max_gap"])<2.e-6 and float(v["max_tv"])<=float(v["max_bound"])+2.e-6
                assert 0<=int(v["over10"])<=int(v["over01"])<=int(v["rows"])
                assert 0<=int(v["switched"])<=int(v["rows"])
                assert 0<=int(v["output_equal"])<=int(v["rows"])
                assert float(v["sum_output2"])>0 and float(v["sum_delta2"])>=0
    return sites,groups,stats,made,obs


def response(sites,groups,stats,made,obs):
    for g in GROUPS:
        for layer in ("all",*LAYERS):
            counts=[stats[s,n,b]for s,n,b in product(groups[g],SEEDS,LAYERS if layer=="all"else(layer,))]
            def total(f):
                return sum(float(x[f])for x in counts)
            n=int(total("rows"))
            yield dict(group=g,stage=layer,rows=n,avg_tv=total("sum_tv")/n,avg_bound=total("sum_bound")/n,
                       max_tv=max(float(x["max_tv"])for x in counts),max_gap=max(float(x["max_gap"])for x in counts),
                       over01_pct=100*total("over01")/n,over10_pct=100*total("over10")/n,
                       switched_pct=100*total("switched")/n,identical_pct=100*total("output_equal")/n,
                       output_rel=sqrt(total("sum_delta2")/total("sum_output2")),
                       mean_bias=total("bias_l1")/total("elements"))


def maps(sites,groups,stats,made,obs):
    for g,k in product(GROUPS,KINDS):
        source=groups[g]
        rows=[[obs[s,k+"_"+n]for s in source]for n in SEEDS]
        fields=[made[s,k+"_"+n]for n,s in product(SEEDS,source)]
        def metric(t):
            return mean(score(v,g=="corridor",t) for v in rows)
        def benefit(s,n):
            return float(obs[s,"live_"+n]["ok10_pct"])-float(obs[s,k+"_"+n]["ok10_pct"])
        deltas=[mean(benefit(s,n)for n in SEEDS)for s in source]
        delta=[score([obs[s,"live_"+n]for s in source],g=="corridor","ok10_pct")-
               score(v,g=="corridor","ok10_pct")for v,n in zip(rows,SEEDS,strict=True)]
        yield dict(group=g,control=k,sequences=len(source),seeds=len(SEEDS),live_minus=mean(delta),
                  positive=sum(x>0 for x in deltas),negative=sum(x<0 for x in deltas),
                  min_seed=min(delta),max_seed=max(delta),
                  changed=sum(int(q["previous_new"])+int(q["previous_old"]) for q in fields),
                  from_reference=sum(int(q["prior_new"])+int(q["prior_old"]) for q in fields),
                  atoms=sum((int(q["size"])-148)//20 for q in fields),
                  **{t:metric(t)for t in QUALITY})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=validate()
    output("attention_summary",response(*data),args.check)
    output("attention_effect",maps(*data),args.check)
