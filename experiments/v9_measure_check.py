"""Paired image and depth identities, including explicitly empty profile sets."""
from math import isfinite,log10
from statistics import mean
from experiments.v8_real_grid_check import METRICS,LOWER,metric


def check_scores(q,expected,base):
    numerical={k:v for k,v in q.items() if k not in ("scene","path","sensor","method","reader","arm","pose","mode")}
    assert all(isfinite(float(v))for v in numerical.values())
    assert all(q[k]==expected[k]for k in ("views","valid","edge","long_n","r3_n","r7_n",
                                                  "sse","valid_sse","psnr","known_psnr","ssim","lpips"))
    assert all(q[k]==base[k]for k in ("views","valid","edge","long_n","r3_n","r7_n"))
    nums={k:int(q[k])for k in ("valid","hits","ok2","ok10","close","distant","miss","gain","harm",
           "fixed","broken","added_near","removed_near","edge","edge10","r3_n","r7_n","r3_hit","r7_hit")}
    assert min(nums.values())>=0
    assert nums["valid"]==nums["hits"]+nums["miss"]>0
    assert nums["hits"]==nums["ok10"]+nums["close"]+nums["distant"]
    assert nums["ok2"]<=nums["ok10"] and nums["edge10"]<=min(nums["edge"],nums["ok10"])
    assert all(nums[t+"_hit"]<=nums[t+"_n"]for t in ("r3","r7"))
    assert nums["ok10"]-int(expected["ok10"])==nums["gain"]-nums["harm"]
    assert nums["ok10"]-int(base["ok10"])==nums["fixed"]-nums["broken"]
    assert nums["close"]-int(base["close"])==nums["added_near"]-nums["removed_near"]
    assert 0<int(q["valid_sse"])<=int(q["sse"])<=int(q["views"])*640*480*3*255**2
    for name,n,k in (("psnr",int(q["views"])*640*480,"sse"),("known_psnr",int(q["valid"]),"valid_sse")):
        assert abs(10.*log10(3*n*255**2/int(q[k]))-float(q[name]))<1.e-8


def value(q,k):
    if k in ("r3","r7")and not int(q[k+"_n"]):
        return None
    if k=="edge10"and not int(q["edge"]):
        return None
    return metric(q,k)


def average(values):
    known=[x for x in values if x is not None]
    return mean(known)if known else ""


def output(rows):
    return dict(conditions=len(rows),views=sum(int(r["views"])for r in rows),
                valid=sum(int(r["valid"])for r in rows),
                **{k:average(value(r,k)for r in rows)for k in METRICS},
                **{k:sum(int(r[k])for r in rows)for k in
                   ("r3_hit","r7_hit","r3_n","r7_n","fixed","broken","added_near","removed_near")},
                **{k+"_defined":sum(value(r,k)is not None for r in rows)for k in ("r3","r7","edge10")})


def diff(pairs,paths,k):
    assert len(paths)==len(pairs)
    changes=[]
    for (a,b),s in zip(pairs,paths,strict=True):
        x,y=value(a,k),value(b,k)
        if x is not None and y is not None:
            changes.append((s,x-y))
    sign=-1 if k in LOWER else 1
    drop=[average(d for idx,d in changes if idx!=omit)for omit in sorted(set(paths))]
    drop=[d for d in drop if d!=""]
    return dict(metric=k,paired=len(changes),delta=average(d for _,d in changes),
                wins=sum(d*sign>0 for _,d in changes),losses=sum(d*sign<0 for _,d in changes),
                worst=min((d*sign for _,d in changes),default=""),
                leave_min=min(drop,default=""),leave_max=max(drop,default=""))
