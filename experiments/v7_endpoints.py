"""Audit the shared-world refit and exported service, with both timing protocols."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean,median
from experiments.v7_results import (METRICS,PUBLIC,PANEL,TRIALS,TUM,COR,read,sha,verify_group,
                                     maps,summarize)
from experiments.v7_compare import assay
from experiments.v7_audit_choice import validate,train,causes,MIX
from experiments.v7_verify import KEYS,SUPPLIED,TRACKED
from experiments.v7_tally import cold

WORLD=KEYS+"fixed retain nobirth mute neutral nochoice uniform shuffled_11 unlabelled_11 static raw fullmove geometry without".split()
PRODUCTS=["links","light","protected"]


def material(d,root):
    train(d,root,"material")
    causes(d,root,"material")
    a={(r["kind"],r["seed"]):r for r in read(d/"choice_training.csv")}
    for q in read(d/"material_training.csv"):
        old=a[q["kind"],q["seed"]]
        assert q["schedule"]==old["schedule"]and q["prior"]==old["prior"]
    if root:
        for g,num in (("neighbors",6),("material_probe",24),("cross",6)):
            verify_group(root,g,num)
    items=read(d/"neighbors.csv")
    assert len(items)==len({(t["scene"],t["mode"],t["variant"])for t in items})==666
    if root:
        for t in items:
            p=root/"neighbors"/t["mode"]/t["variant"]/t["scene"]/"catalog.pt"
            assert sha(p)==t["bank"]
    data=read(d/"material_probe.csv")
    assert len(data)==len({(r["scene"],r["arm"],r["seed"],r["variant"])for r in data})==1152
    for t in data:
        assert int(t["n"])==sum(int(t[f"n{i}{j}"]) for i in range(4) for j in range(4))
    for v in ("mix4","camera","surface","missing"):
        for k in ("source","proposal","nearest","catalog","wrong","moment"):
            rows=[t for t in data if t["variant"]==v and t["arm"]==k]
            assert len(rows)==48
            count=[[sum(int(t[f"n{i}{j}"]) for t in rows)for j in range(4)] for i in range(4)]
            rec=[z[i]/sum(z)for i,z in enumerate(count)if sum(z)]
            print("probe",v,k,*[round(x*100,3)for x in [mean(rec),*rec]])
    test=read(d/"cross_scores.csv")
    packets=read(d/"challenge_inputs.csv")
    assert len(test)==len(packets)*12==792
    anchors=validate(test,[(t["scene"],t["variant"]) for t in packets])
    old=read(d/"challenge_scores.csv")
    previous={(t["scene"],t["variant"]):t for t in old if t["arm"]=="second_joint_11"}
    for t in test:
        m=previous[t["scene"],t["variant"]]
        for k in ("legal","n","before_m","potential_m","before_mm","before_deg"):
            assert abs(float(t[k])-float(m[k]))<1.e-4
        for i in range(4):
            assert sum(int(t[f"n{i}{j}"]) for j in range(4))==sum(int(m[f"n{i}{j}"]) for j in range(4))
    if root:
        assert test==[q for i in range(6)for q in read(d/f"cross_{i}.csv")]
    for g in (PANEL[:16],TRACKED+SUPPLIED):
        for v in ("repeat","drift","echo"):
            for a in MIX:
                y=summarize([anchors[s,v,a+"_"+str(j)] for s in g for j in TRIALS])
                print("cross",g[0],v,a,*[round(x,6)for x in y])


def standalone(d,root):
    desc,=read(d/"inference.csv")
    records=read(d/"example.csv")
    assert len(records)==3 and {r["arm"]for r in records}==set(PRODUCTS)
    for t in records:
        assert int(t["views"])==14 and t["scene"]=="1_desk"
        if root:
            p=root/("example"if t["arm"]=="protected"else "example_"+t["arm"])
            assert t["field"]==sha(p/"field.sgx") and t["table"]==sha(root/"example_check"/(t["arm"]+".csv"))
            assert json.loads((p/"result.json").read_text())["model"]==desc["sha256"]
    if root:
        assert sha(root/"inference"/desc["file"])==desc["sha256"]
    maps(d,root,"products",PRODUCTS)
    assay(d,"products",root)


def per_scene(d,root,name="independent"):
    if root:
        verify_group(root,name,5)
    records=read(d/(name+"_batch.csv"))
    rows=read(d/(name+"_maps.csv"))
    assert len(records)==len(rows)==24
    scores={(q["scene"],q["arm"]):q for q in rows}
    assert len(scores)==24
    for s in TUM:
        assert all(len({q[k]for q in records if q["scene"]==s})==1 for k in ("writes","sensor","camera"))
        assert all(len({q[k]for q in rows if q["scene"]==s})==1 for k in ("queries","valid","views"))
    for q in records:
        s,a,j=q["scene"],q["arm"],q["rep"]
        val=scores[s,a+"_"+j]
        assert q["map_id"]==val["field"] and q["size"]==val["size"]
        if root:
            from experiments.v7_cycle import artifact
            assert sha(artifact(root/name/j/a/s,a))==q["map_id"]
            assert sha(root/name/"views"/s/(a+"_"+j+".csv"))==val["table"]
    for a in ("go","protected"):
        t=[q for q in records if q["arm"]==a]
        assert sum(int(x["writes"]) for x in t)==1254
        for j in range(3):
            assert sum(int(scores[s,a+"_"+str(j)]["views"])for s in TUM)==81
        periods=[median(float(q["process_s"]) for q in t if q["scene"]==s)for s in TUM]
        print(a,sum(periods),periods,max(float(v["peak_mib"])for v in t),sum(int(q["other"])for q in t),
              [round(mean(float(q[k])for q in rows if q["arm"].startswith(a+"_")),6)for k in METRICS])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--part",choices=("material","maps","products","complete","independent","quiet"),default="material")
    p.add_argument("--live",action="store_true")
    a=p.parse_args()
    root=Path(os.environ["SG_RUN"]) if a.live else None
    d=root/"results" if root else PUBLIC
    if a.part=="material":
        material(d,root)
    elif a.part=="maps":
        maps(d,root,"world",WORLD)
        assay(d,"world",root)
    elif a.part=="products":
        standalone(d,root)
    elif a.part=="complete":
        cold(d,root,"complete")
    else:
        per_scene(d,root,a.part)
