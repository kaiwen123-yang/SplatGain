"""Reconstruct the saved colour comparisons, including signed changes and reverse-direction controls."""
import argparse
from itertools import product
from math import log10,isfinite
from statistics import mean
from experiments.v8_check import HERE,table,index
from experiments.v8_cost_check import TUM
from experiments.v8_exchange_check import cohorts
from experiments.v8_joint_check import output

ARMS=tuple(f"{mode}_{n}" for mode,n in product(("unit","anchor"),(0,1,3)))
EXTRA=tuple(f"{a}_{k}" for a in ARMS if not a.endswith("_0") for k in ("flat","reverse"))
MODES=("original",*ARMS,*EXTRA)
MEASURE=("psnr","ssim","lpips")


def check():
    sites,groups=cohorts()
    groups["fr1"]=TUM
    obs=index(table(HERE/"radiance_score.csv"),"scene arm",[sites,MODES])
    made=index(table(HERE/"radiance.csv"),"scene arm",[sites,ARMS])
    known=index(table(HERE/"validation_score.csv"),"scene arm")
    other=index(table(HERE/"residual_score.csv"),"scene arm")
    inputs=index(table(HERE/"protected_data.csv"),"scene")
    for s in sites:
        baseline=known[s,"odds_1"]if s in TUM else other[s,"odds_11"]
        for arm in MODES:
            v=obs[s,arm]
            for k in ("views","channels","ok10","valid"):
                assert v[k]==baseline[k]
            assert abs(10.*log10(int(v["channels"])*255**2/int(v["sse"]))-float(v["psnr"]))<1.e-9
            assert all(isfinite(float(v[k])) for k in MEASURE)
            if arm=="original":
                assert v["sse"]==baseline["sse"]
                assert all(abs(float(v[k])-float(baseline[k]))<1.e-5 for k in MEASURE)
        for a in ARMS:
            row=made[s,a]
            assert all(isfinite(float(v)) for k,v in row.items() if k not in ("scene","arm"))
            n=int(row["points"])
            before=int(row["original_bytes"])
            assert before==148+n*20 and row["views"]==inputs[s,]["frames"]
            assert int(row["size"])==before+49+3*n*int(a[-1])
            assert 0<=int(row["slopes"])<=n and float(row["max_color_difference"])<.0005
            if a.endswith("_0"):
                assert int(row["slopes"])==0
            mode="weighted" if a.startswith("anchor_") else "sse"
            delta=float(row["after_"+mode])-float(row["base_"+mode])
            assert abs(float(row["delta"])-delta)<1.e-6
            assert abs(float(row["bound"])+float(row["excess"])-delta)<1.e-6
            common=made[s,a[:-1]+"0"]
            assert float(row["bound"])<=float(common["bound"])+.0001
            assert float(row["bound"])<=0.
    return made,obs,groups


def summary(made,obs,groups):
    for key,seq in groups.items():
        for a in MODES:
            raw=[obs[s,a] for s in seq]
            def metric(k):
                if key!="corridor":
                    return mean(float(x[k])for x in raw)
                if k=="psnr":
                    return 10.*log10(255**2*sum(int(x["channels"])for x in raw)/sum(int(x["sse"])for x in raw))
                return sum(float(x[k])*int(x["views"])for x in raw)/sum(int(x["views"])for x in raw)
            file=a.removesuffix("_flat").removesuffix("_reverse")
            total=sum(int(made[s,"unit_0"]["original_bytes"])if a=="original"else int(made[s,file]["size"])for s in seq)
            yield dict(group=key,arm=a,sites=len(seq),bytes=total,**{k:metric(k)for k in MEASURE})


def contrasts(made,obs,groups):
    for a in ARMS:
        others=["original"]
        if not a.endswith("_0"):
            others.extend([a[:-1]+"0",a+"_flat",a+"_reverse"])
        if a.endswith("_3"):
            others.append(a[:-1]+"1")
        for b,k in product(others,MEASURE):
            v=[float(obs[s,a][k])-float(obs[s,b][k])for s in groups["public"]]
            sign=-1 if k=="lpips" else 1
            leave=[mean(v[:i]+v[i+1:])for i in range(len(v))]
            yield dict(arm=a,reference=b,metric=k,mean=mean(v),wins=sum(x*sign>0. for x in v),
                       losses=sum(x*sign<0. for x in v),minimum=min(v),maximum=max(v),
                       omit_min=min(leave),omit_max=max(leave))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    values=check()
    output("radiance_summary",summary(*values),a.check)
    output("radiance_effect",contrasts(*values),a.check)
    print("positive excess",sum(float(v["excess"])>0. for v in values[0].values()))
