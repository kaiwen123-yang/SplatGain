"""Verify camera-admission maps, mocap pairing and counterfactuals from scene aggregates."""
import argparse
from itertools import product
from math import isfinite
from statistics import mean

from experiments.v8_check import HERE, index, table
from experiments.v8_cost_check import QUALITY
from experiments.v8_exchange_check import GROUPS, panel, score
from experiments.v8_joint_check import CASES, SEEDS, MODES, output

TYPES = ("joint","plain","pool","outer","unpaired")
MODELS = ("analytic", *(f"{k}_{n}" for n in SEEDS for k in TYPES))
EXTRA = ("joint_11","unpaired_11")
LEVELS = ("zero","quarter","half","full")
LABELS = tuple(a+"__"+k for k in MODELS for a in
               (("guard","mean","half","wrong") if k in EXTRA else ("guard",)))
METRICS = tuple(k+"_"+unit for k in ("first","rigid","local") for unit in ("mm","deg"))


def verify():
    ref = ("compact","separate")
    rows,groups = panel("admission_score.csv",(*ref,*LABELS),ref)
    scenes = groups["public"]+groups["corridor"]
    info = index(table(HERE/"admission.csv"),"scene condition arm",[scenes,CASES,LABELS])
    truth = index(table(HERE/"admission_truth.csv"),"scene condition arm",[groups["TUM"],CASES,LABELS])
    old = index(table(HERE/"joint_motion_score.csv"),"scene condition arm")
    poses = index(table(HERE/"joint_motion.csv"),"scene condition arm")
    anchors = index(table(HERE/"joint_truth.csv"),"scene condition arm")
    for (s,c,a),r in info.items():
        action,key = a.split("__")
        assert r["cameras"]==poses[s,c,key]["cameras"]
        n = int(r["cameras"])
        assert n==sum(int(r[t]) for t in LEVELS)
        assert min(int(r[t]) for t in LEVELS)>=0 and 0<=int(r["low_support"])<=n
        assert all(isfinite(float(r[t])) and float(r[t])>=0 for t in MODES)
        if action in ("guard","mean"):
            assert int(r["zero"])>=int(r["low_support"])
        if action=="half":
            assert int(r["half"])==n
        if action=="wrong":
            assert all(r[t]==info[s,c,"guard__"+key][t] for t in (*LEVELS,"low_support"))
        if s in groups["TUM"]:
            t = truth[s,c,a]
            assert t["pairs"]==anchors[s,c,key]["pairs"] and int(t["pairs"])<=n
            assert all(isfinite(float(t[m])) and float(t[m])>=0 for m in METRICS)
        if c=="natural":
            assert float(r["response_mm"])<1.e-5 and float(r["response_mrad"])<1.e-5
        if int(r["full"])==n:
            assert rows[s,c,a]["ok10"]==old[s,c,key]["ok10"]
    assert sum(int(anchors[s,"natural","separate"]["pairs"]) for s in groups["TUM"])==585
    return groups,rows,info,truth,old,poses,anchors


def aggregate(groups,rows,info,truth,old,poses,anchors):
    for g,c in product(GROUPS,CASES):
        sites = groups[g]
        for a in ("separate",*MODELS,*LABELS):
            is_new = "__" in a
            v = [(rows if is_new else old)[s,c,a] for s in sites]
            w = [(info if is_new else poses)[s,c,a] for s in sites]
            def count(k):
                return sum(int(r[k]) for r in w)
            yield dict(group=g,condition=c,arm=a,scenes=len(sites),cameras=count("cameras"),
                       **{k:count(k) if is_new else "" for k in ("low_support",*LEVELS)},
                       **{k:mean(float(r[k]) for r in w) for k in MODES},
                       **{k:score(v,g=="corridor",k) for k in QUALITY})


def motion(groups,rows,info,truth,old,poses,anchors):
    sites = groups["TUM"]
    for c,a in product(CASES,("separate",*MODELS,*LABELS)):
        t = [truth[s,c,a] if "__" in a else anchors[s,c,a] for s in sites]
        yield dict(condition=c,arm=a,pairs=sum(int(r["pairs"]) for r in t),
                   **{m:mean(float(r[m]) for r in t) for m in METRICS},
                   local_better=sum(float(r["local_mm"])<float(anchors[r["scene"],c,"separate"]["local_mm"]) for r in t))


def differences(groups,rows,info,truth,old,poses,anchors):
    crossed = index(table(HERE/"exchange.csv"),"scene condition arm")
    for c,kind in product(CASES,(*TYPES,"analytic")):
        refs = ["full","separate"]
        if kind in ("joint","unpaired"):
            refs.extend(("fixed_pose","wrong","mean","half"))
        for ref,m in product(refs,(*QUALITY,*METRICS)):
            sites = groups["TUM" if m in METRICS else "public"]
            seeds = ("11",) if ref in ("wrong","mean","half") or kind=="analytic" else SEEDS
            def contrast(s,n):
                model = kind if kind=="analytic" else kind+"_"+n
                source = truth if m in METRICS else rows
                before = anchors if m in METRICS else old
                actual = source[s,c,"guard__"+model]
                if ref=="full":
                    other = before[s,c,model]
                elif ref=="separate" or (ref=="fixed_pose" and m in METRICS):
                    other = before[s,c,"separate"]
                elif ref=="fixed_pose":
                    other = crossed[s,c,"raw_"+model]
                else:
                    other = source[s,c,ref+"__"+model]
                return float(actual[m])-float(other[m])
            v = [mean(contrast(s,n) for n in seeds) for s in sites]
            t = [mean(contrast(s,n) for s in sites) for n in seeds]
            assert abs(mean(v)-mean(t))<1.e-10
            yield dict(condition=c,model=kind,reference=ref,metric=m,sequences=len(v),seeds=len(t),
                       delta=mean(v),positive=sum(x>0. for x in v),negative=sum(x<0. for x in v),
                       min_seed=min(t),max_seed=max(t),min_sequence=min(v),max_sequence=max(v))


def run(test):
    data = verify()
    output("admission_summary",aggregate(*data),test)
    output("admission_mocap",motion(*data),test)
    output("admission_effect",differences(*data),test)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    run(p.parse_args().check)
