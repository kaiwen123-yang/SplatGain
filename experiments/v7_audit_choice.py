"""Third cycle receipts, attribution transfer and actual damage / recovery."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import (PANEL,TRIALS,PUBLIC,KINDS,ARMS,VARIANTS,TUM,ETH,SCAN,COR,
    sha,verify_group,read,subset,maps,summarize)
from experiments.v7_verify import GUARD,SUPPLIED,TRACKED
from experiments.v7_compare import assay,SCENES

TESTS=ARMS+"blank flatpose loose nochoice uniform".split()
CANDIDATES=GUARD[:19]+["nochoice","uniform"]+GUARD[19:]
METHODS=("first","second","third")
MIX=("joint","pooled","outer","both")


def train(d,root,group="choice"):
    data=read(d/(group+"_training.csv"))
    idx={(r["kind"],r["seed"]):r for r in data}
    assert len(idx)==len(data)==len({r["weights"] for r in data})==18
    packets=read(d/"actions.csv")
    assert len(packets)==len({(t["start"],t["scene"],t["variant"])for t in packets})==600
    for j in TRIALS:
        cohort=[idx[k,str(j)]for k in KINDS]
        for name in ("prior","schedule","start"):
            assert len({q[name]for q in cohort})==1
    for t in data:
        sizes={"choice":43123572,"material":43301813,"value":43590076,"graph":43301813,"scaled":43301813}
        assert int(t["steps"])==648 and int(t["parameters"])==sizes[group]
        assert min(float(t[k])for k in ("trunk","head"))>0
        if root:
            import torch
            d0=root/group/"trained"/(t["kind"]+"_"+t["seed"])
            assert sha(d0/"net.pt")==t["weights"]and sha(d0/"curve.csv")==t["history"]
            weights,state=(torch.load(d0/f,weights_only=True,mmap=True,map_location="cpu")for f in ("net.pt","state.pt"))
            assert all(torch.equal(w,state["model"][k])for k,w in weights.items())
            assert len(state["history"])==648 and state["schedule"]==t["schedule"]
            assert len(state["optimizer"]["state"])==len(weights)
            assert all(int(w["step"])==648 for w in state["optimizer"]["state"].values())
    if root:
        verify_group(root,"opticaldata",6)
        verify_group(root,group,26)
        for t in packets:
            f=root/"actions"/t["start"]/t["variant"]/t["scene"]/"response.pt"
            assert sha(f)==t["file"]
    print("verified",len(data),"models",sum(int(t["steps"])for t in data),"steps")


def validate(data,keys):
    result={(t["scene"],t["variant"],t["arm"]):t for t in data}
    assert len(data)==len(result)
    for s,v in keys:
        group=[t for t in data if (t["scene"],t["variant"])==(s,v)]
        assert len(group)
        for k in ("n","legal","before_mm","before_deg","potential_m","before_m"):
            numbers=[float(t[k])for t in group]
            assert max(numbers)-min(numbers)<1.e-4
        counts=None
        for t in group:
            observed=[sum(int(t[f"n{i}{j}"])for j in range(4))for i in range(4)]
            if counts is None:
                counts=observed
            assert counts==observed and sum(counts)==int(t["n"])<=int(t["legal"])
            assert all(math.isfinite(float(t[k]))for k in ("nll","brier","after_m","after_mm","after_deg"))
            assert float(t["earned_m"])<=float(t["potential_m"])+1.e-4
    return result


def causes(d,root,group="choice"):
    rows=read(d/(group+"_causes.csv"))
    assert len(rows)==len(PANEL[:16])*len(VARIANTS)*len(TESTS)
    assert set(q["arm"]for q in rows)==set(TESTS)
    table=validate(rows,[(s,v)for s in PANEL[:16] for v in VARIANTS])
    if root:
        assert rows==[t for j in range(6)for t in read(root/group/"results"/f"cause_{j}.csv")]
    old=read(d/"anchor_causes.csv")
    for r in old:
        key=r["scene"],r["variant"],r["arm"]
        if key in table:
            for k in ("n","legal","potential_m","before_m"):
                assert abs(float(table[key][k])-float(r[k]))<1.e-4
    for v in VARIANTS:
        for a in KINDS+["nochoice","fixed","mute","neutral","uniform","blank"]:
            match=[t for t in rows if t["variant"]==v and t["arm"].split("_")[0]==a]
            print(v,a,*[round(x,6)for x in summarize(match)])


def challenge(d,root):
    rows=read(d/"challenge_scores.csv")
    packets=read(d/"challenge_inputs.csv")
    assert len(packets)==66 and len(rows)==66*40
    table=validate(rows,[(q["scene"],q["variant"])for q in packets])
    arms={f"{net}_{arm}_{i}"for arm in MIX for i in TRIALS for net in METHODS}|{"nochoice","fixed","neutral","mute"}
    assert {t["arm"]for t in rows}==arms
    for t in packets:
        assert table[t["scene"],t["variant"],"fixed"]["n"]==t["samples"]
        if root:
            assert t["hash"]==sha(root/"challenge"/t["variant"]/t["scene"]/"trial.pt")
    if root:
        for name in ("challenge_inputs","challenge_score"):
            verify_group(root,name,6)
        assert rows==[r for i in range(6)for r in read(d/f"challenge_score_{i}.csv")]
    for g in (PANEL[:16],TRACKED+SUPPLIED):
        for v in ("repeat","drift","echo"):
            for net in METHODS:
                for a in MIX:
                    observations=[table[s,v,f"{net}_{a}_{j}"]for j in TRIALS for s in g]
                    print(g[0],v,net,a,*[round(x,5)for x in summarize(observations)])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--part",choices=["fit","maps","transfer","side"],default="fit")
    p.add_argument("--live",action="store_true")
    a=p.parse_args()
    root=Path(os.environ["SG_RUN"])if a.live else None
    d=root/"results"if root else PUBLIC
    if a.part=="fit":
        train(d,root)
        causes(d,root)
    elif a.part=="maps":
        maps(d,root,"actionmap",CANDIDATES)
        assay(d,"actionmap",root)
    elif a.part=="side":
        subset(d,root,"side",SCENES+("lap3","1_desk"),("direct",),18)
        assay(d,"side",root)
    else:
        challenge(d,root)
