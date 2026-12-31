"""Audit frozen camera / surface exchanges and attribute changes to each recorded donor."""
from itertools import product, combinations
from math import isclose
from experiments.v9_psnr import pooled_psnr
from statistics import mean
import argparse

from experiments.v8_check import HERE, index, table
from experiments.v8_cost_check import QUALITY
from experiments.v8_joint_check import CASES, SEEDS, LAPS, output
from experiments.v8_ray_check import check
from experiments.v8_residual_check import domain


LABELS = ("raw", "joint", "unpaired")
REFERENCE = ("compact", "separate", *(f"{k}_{n}" for n in SEEDS for k in LABELS[1:]))
PAIRS = tuple((c,e,n) for n in SEEDS for c,e in product(LABELS,repeat=2) if c!=e)
ARMS = (*REFERENCE, *(f"{c}_{e}_{n}" for c,e,n in PAIRS))
GROUPS = ("public", "corridor", "TUM", "ETH3D", "scans")


def cohorts():
    scenes = [v["scene"] for v in table(HERE/"birth_data.csv")
              if not v["scene"].startswith("fit") and v["mode"]=="natural"]
    assert len(scenes)==len(set(scenes))==25
    assert not set(scenes).intersection(v["scene"] for v in table(HERE/"prospective_data.csv"))
    d = {k:[s for s in scenes if domain(s)==k] for k in GROUPS[1:]}
    d["public"] = [s for s in scenes if s not in LAPS]
    assert [len(d[k]) for k in GROUPS]==[22,3,7,6,9]
    return scenes,d


def panel(file,arms,diagonal):
    scenes,groups = cohorts()
    obs = index(table(HERE/file),"scene condition arm",[scenes,CASES,arms])
    prior = index(table(HERE/"joint_motion_score.csv"),"scene condition arm")
    for s,c in product(scenes,CASES):
        sub = {(s,a):{k:v for k,v in obs[s,c,a].items() if k!="condition"} for a in arms}
        check(sub,s,arms,prior[s,c,"compact"])
        for a in diagonal:
            for k,v in obs[s,c,a].items():
                y = prior[s,c,a][k]
                if k in ("ssim","lpips","abs_m","mae_cm"):
                    assert isclose(float(v),float(y),abs_tol=1.e-6), (s,c,a,k,v,y)
                else:
                    assert v==y, (s,c,a,k,v,y)
    return obs,groups


def score(rows,weighted,metric):
    def total(k):
        return sum(int(r[k]) for r in rows)
    if not weighted:
        return mean(float(r[metric]) for r in rows)
    if metric.endswith("_pct"):
        return 100.*total(metric[:-4])/total("valid")
    if metric=="psnr":
        return pooled_psnr(total("channels"),total("sse"))
    return sum(float(r[metric])*int(r["views"]) for r in rows)/total("views")


def name(camera,surface,n):
    if camera!=surface:
        return f"{camera}_{surface}_{n}"
    return "separate" if camera=="raw" else f"{camera}_{n}"


def summary(obs,groups):
    for g,c,a,b in product(GROUPS,CASES,LABELS,LABELS):
        source = [[obs[s,c,name(a,b,n)] for s in groups[g]] for n in SEEDS]
        def totals(k):
            return sum(int(v[k]) for v in source[0])
        yield dict(group=g,condition=c,camera=a,surface=b,scenes=len(groups[g]),
                   views=totals("views"),valid=totals("valid"),
                   **{k:mean(score(rows,g=="corridor",k) for rows in source) for k in QUALITY})


def effect(obs,groups):
    """Two replacement orders. Average marginal effects add to the diagonal contrast."""
    for g,c,(a,b),k in product(GROUPS,CASES,combinations(LABELS,2),QUALITY):
        def decompose(sites,n):
            def read(x,y):
                v = [obs[s,c,name(x,y,n)] for s in sites]
                return score(v,g=="corridor",k)
            aa,ba,ab,bb = read(a,a),read(b,a),read(a,b),read(b,b)
            step1,step2 = ba-aa,bb-ab
            cam = .5*(step1+step2)
            mat = .5*((ab-aa)+(bb-ba))
            assert abs(cam+mat-(bb-aa))<1.e-10
            return dict(total=bb-aa,camera=cam,surface=mat,interaction=step2-step1,
                        camera_first=step1,camera_last=step2,surface_first=ab-aa,surface_last=bb-ba)
        trials = [decompose(groups[g],n) for n in SEEDS]
        sites = [[decompose([s],n) for n in SEEDS] for s in groups[g]]
        row = {f:mean(t[f] for t in trials) for f in trials[0]}
        for f in ("camera","surface","total"):
            row[f+"_min"] = min(t[f] for t in trials)
            row[f+"_max"] = max(t[f] for t in trials)
            row[f+"_positive"] = sum(mean(t[f] for t in seq)>0. for seq in sites)
            row[f+"_negative"] = sum(mean(t[f] for t in seq)<0. for seq in sites)
        yield dict(group=g,condition=c,source=a,target=b,metric=k,**row)


def run(test):
    obs,groups = panel("exchange.csv",ARMS,REFERENCE)
    assert len(obs)==1300 and len(PAIRS)==18
    output("exchange_summary",summary(obs,groups),test)
    output("exchange_effect",effect(obs,groups),test)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    run(p.parse_args().check)
