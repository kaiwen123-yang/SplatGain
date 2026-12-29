"""Audit address support, term interventions, graph refits, optimizer histories and natural pose."""
import argparse
import math
import json
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import (PANEL,PUBLIC,read,sha,verify_group,TUM,TRIALS,VARIANTS,maps)
from experiments.v7_compare import MIX,assay
from experiments.v7_verify import TRACKED
from experiments.v7_endpoints import WORLD
from experiments.v7_audit_choice import train,causes

ACTORS=[a+"_"+str(j)for a in MIX for j in TRIALS]


def influence(d,root):
    raw=read(d/"influence.csv")
    records={(t["group"],t["scene"],t["variant"],t["arm"]):t for t in raw}
    assert len(raw)==len(records)==1536
    if root:
        verify_group(root,"influence",6)
        assert raw==[t for i in range(6)for t in read(d/f"influence_{i}.csv")]
    for g in ("material","value"):
        weights={t["kind"]+"_"+t["seed"]:t["weights"]for t in read(d/(g+"_training.csv"))}
        original={(t["scene"],t["variant"],t["arm"]):t for t in read(d/(g+"_causes.csv"))}
        drift=[]
        for s in PANEL[:16]:
            for v in VARIANTS:
                for a in ACTORS:
                    t=records[g,s,v,a]
                    r=original[s,v,a]
                    assert t["model"]==weights[a]and t["legal"]==r["legal"]
                    assert 0<=int(t["strongest"])<=int(t["covered"])<=int(t["hits"])<=int(t["legal"])
                    assert 0<=int(t["shared"])<=int(t["entries"])
                    assert 0<=float(t["same_mass"])<=float(t["mass"])
                    assert 0<=float(t["other_mass"])<=float(t["mass"])
                    assert max(float(t[k])for k in ("max_dx","max_dd"))<1.e-4
                    assert all(0<=float(t[k])<=1. for k in ("prior_trace","prior_pos","prior_rot"))
                    dx=abs(float(t["full_mm"])-float(r["after_mm"]))
                    dr=abs(float(t["full_deg"])-float(r["after_deg"]))
                    assert dx<.01 and dr<.0001
                    drift.append((dx,dr))
        print(g,"repeat delta mm/degrees",max(x[0]for x in drift),max(x[1]for x in drift))
        for v in VARIANTS:
            for a in MIX:
                t=[records[g,s,v,f"{a}_{j}"]for s in PANEL[:16]for j in TRIALS]
                def avg(k):
                    return mean(float(x[k])for x in t)
                values=[avg("prior_trace"),avg("covered")/avg("hits"),avg("same_mass")/avg("mass"),
                        avg("other_mass")/avg("mass")]
                values+=[avg(k+"_mm")for k in ("full","prior","no_old","no_prior","prior_shift","no_old_shift")]
                print(g,v,a,*[round(num,6)for num in values])


def fit(d,root,group):
    train(d,root,group)
    causes(d,root,group)
    ref={(q["kind"],q["seed"]):q for q in read(d/"material_training.csv")}
    for t in read(d/(group+"_training.csv")):
        previous=ref[t["kind"],t["seed"]]
        assert all(previous[k]==t[k] for k in ("schedule","start","prior","steps","parameters"))


def motion(d,root):
    scenes=TUM+TRACKED
    raw=read(d/"motion2.csv")
    idx={(q["scene"],q["arm"]):q for q in raw}
    baseline={(q["scene"],q["arm"]):q for q in read(d/"mocap.csv")}
    keys=("ate_rmse_m","rpe_translation_rmse_m","rpe_rotation_rmse_rad","translation_mm","rotation_deg")
    assert len(raw)==len(idx)==7*52
    if root:
        verify_group(root,"motion2",14)
        assert raw==[t for s in scenes for t in read(d/f"motion2_{s}.csv")]
    for s in scenes:
        origin=baseline[s,"original"]
        if root:
            folder=root/"motion2"/s
            seal=json.loads((folder/"seal.json").read_text())
            assert seal["file"]==sha(folder/"poses.npz")and seal["scene"]==s and seal["groups"]==52
        for a in ("original","graph","photo","combination",*(g+"_"+k for g in ("fourth","value","graph","scaled")for k in ACTORS)):
            q=idx[s,a]
            assert q["writes"]==origin["writes"] and q["referenced"]==origin["referenced"]
            assert all(math.isfinite(float(q[k]))and float(q[k])>=0 for k in keys)
            if (s,a)in baseline:
                assert max(abs(float(q[k])-float(baseline[s,a][k]))for k in keys)<.005
    for cohort in (TUM,TRACKED,scenes):
        for a in ("original",*(g+"_"+k for g in ("fourth","value","graph","scaled")for k in MIX)):
            names=(a,) if a=="original" else [a+"_"+str(j)for j in TRIALS]
            def value(s,k):
                return mean(float(idx[s,n][k])for n in names)
            print(len(cohort),a,*[round(mean(value(s,k)for s in cohort)*f,6)for k,f in zip(keys,(1000,1000,180/math.pi,1,1))],
             *[sum(value(s,k)<float(idx[s,"original"][k])for s in cohort)for k in keys[:3]])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--part",choices=("influence","graph","scaled","visible","rescaled","motion2"),required=True)
    p.add_argument("--live",action="store_true")
    a=p.parse_args()
    root=Path(os.environ["SG_RUN"])if a.live else None
    d=root/"results"if root else PUBLIC
    if a.part=="influence":
        influence(d,root)
    elif a.part=="motion2":
        motion(d,root)
    elif a.part in ("graph","scaled"):
        fit(d,root,a.part)
    else:
        maps(d,root,a.part,WORLD)
        assay(d,a.part,root)
