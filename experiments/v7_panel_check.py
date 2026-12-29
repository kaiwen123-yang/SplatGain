"""Shared-camera resolution, RGB proposals and frozen-activation readouts."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,verify_group,TUM,TRIALS,METRICS
from experiments.v7_owner_check import INNER,KINDS

SPLITS=("low","half","full")


def resolution(d,root):
    if root:
        verify_group(root,"resolution",36)
    pairs=read(d/"resolution_inputs.csv")
    ext=read(d/"resolution_external.csv")
    outputs=read(d/"resolution_own.csv")
    tables=read(d/"resolution_views.csv")
    idx={(q["scene"],q["level"]):q for q in pairs}
    scores={(q["scene"],q["arm"]):q for q in tables}
    assert len(pairs)==len(idx)==12 and len(ext)==len(outputs)==24
    assert len(scores)==len(tables)==24+sum(int(q["valid"])for q in ext)
    baseline=read(d/"quiet_batch.csv")
    for s in TUM:
        r,=[t for t in baseline if (t["scene"],t["rep"],t["arm"])==(s,"0","protected")]
        assert r["sensor"]==idx[s,"low"]["sensor"]
        assert len({idx[s,k]["initial"]for k in SPLITS})==1
        for level,w in zip(SPLITS,(160,320,640)):
            t=idx[s,level]
            f=640//w
            phase=int(f>1)
            assert int(t["width"])==w and int(t["height"])==480//f and r["writes"]==t["writes"]
            assert float(t["cx"])==(319.5-phase)/f and float(t["cy"])==(239.5-phase)/f
            assert float(t["fx"])==float(t["fy"])==525/f and t["camera"]==r["camera"]
            if root:
                from experiments.v3ad_baseline import files
                folder=root/"resolution"/level/"inputs"/s/"tracker/mav0"
                frames,checksum=files(folder)
                assert checksum==t["sensor"] and len(frames)==int(t["writes"])and sha(folder/"gt_trajectory.csv")==t["camera"]
        for k in ("views","valid","queries"):
            assert len({t[k]for t in tables if t["scene"]==s})==1
    for q in outputs+ext:
        s=q["scene"]
        external="level"in q
        mode=q["level"] if external else q["arm"].split("_")[0]
        a=mode+"_go_"+q["rep"]if external else q["arm"]
        b=idx[s,mode]
        assert q["sensor"]==b["sensor"] and q["camera"]==b["camera"]
        if external:
            if q["valid"]!="1":
                assert (s,a) not in scores
                print("not delivered",s,a,q["status"],q["paired"])
                continue
            assert q["writes"]==q["keyframes"]==q["paired"]==b["writes"]
            assert max(float(q["max_m"]),float(q["max_rad"]))<1.e-6 and q["exact"]=="1"
        else:
            assert (int(q["links"])==0)==a.endswith("_sensor")
        assert q["field"]==scores[s,a]["field"]
        if root:
            folder=root/"resolution"
            if external:
                p=folder/mode/("repeat"+q["rep"])/"runs"/s
                f=p/"goRun/gs/merged"/("iteration_"+q["writes"])/"point_cloud.ply"
                assert sha(p/"stdout.log")==q["log"]
            else:
                f=folder/"splat"/s/(a+".sgx")
            assert sha(f)==q["field"] and sha(folder/"views"/s/(a+".csv"))==scores[s,a]["table"]
    for level in SPLITS:
        assert sum(int(idx[s,level]["writes"])for s in TUM)==418
        for a in ("sensor","links","go"):
            subset=[r for r in tables if r["arm"].startswith(level+"_"+a)]
            if not subset:
                continue
            print(level,a,len(subset),*[round(mean(float(r[k])for r in subset),6)for k in METRICS])


def stereo(d,root):
    data=read(d/"stereo_inputs.csv")
    refs={t["scene"]:t for t in read(d/"object_train_features.csv")}
    q=read(d/"stereo_readouts.csv")
    idx={(r["scene"],r["arm"],r["role"]):r for r in q}
    assert len(data)==len(refs)==24 and {t["scene"]for t in data}==set(refs)
    assert len(q)==len(idx)==24*7*7
    if root:
        verify_group(root,"stereo",48)
    for r in data:
        s=r["scene"]
        assert r["source"]==refs[s]["evidence_sha"]and int(r["strict"])<=int(r["mutual"])<=int(r["unique"])<=int(r["valid"])<=int(r["selected"])
        assert int(r["mutual"])==int(r["unsupported"])+int(r["sensor"])
        if root:
            assert sha(root/"object_study/stereo"/s/"rgb.pt")==r["file"]
            assert [t for t in q if t["scene"]==s]==read(d/("stereo_"+s+".csv"))
        for a in ("valid","unique","mutual","strict","sensor","unsupported","cross"):
            for label in ("object","missing","measured","front","sides","other","near_object"):
                t=idx[s,a,label]
                assert int(t["n"])>=int(t["selected"])>=int(t["used"])>=int(t["ok10"])>=int(t["ok2"])
                assert int(t["used"])==sum(int(t[k])for k in ("ok10","close","far"))
                assert all(t[k]==idx[s,"valid",label][k]for k in ("selected","n","raw2","raw10","no_return","near_return"))
            for k in ("n","selected","used","ok10","raw2","raw10"):
                assert int(idx[s,a,"object"][k])==sum(int(idx[s,a,c][k])for c in ("measured","missing"))
    for tag,cohort in (("fit",set(refs)-set(INNER)),("inner",INNER)):
        for mode in ("valid","unique","mutual","strict","unsupported"):
            for r in ("missing","front","sides","near_object"):
                print(tag,mode,r,*[sum(int(idx[s,mode,r][k])for s in cohort)
                      for k in ("n","selected","used","ok2","ok10","close","far","raw10")])


def mechanism(d,root,j):
    tag="intervene_"+str(j)
    rows=read(d/(tag+".csv"))
    control=("live","mute","permute","nocross","uniform","noimage","nopatch","nofront","noview","swap","nophase","flatattention")
    table={(r["scene"],r["kind"],r["arm"]):r for r in rows}
    assert len(table)==len(rows)==4*(12+12+11+11+3+3+5)
    if root:
        verify_group(root,tag,7)
    for k in (*KINDS,"local"):
        group=[v for v in rows if v["kind"]==k]
        if root:
            assert group==read(d/(tag+"_"+k+".csv"))
            record=json.loads((root/"ownership"/(k+"_"+str(j))/"receipt.json").read_text())
            assert all(t["model"]==record["weights"]for t in group)
        for flag in dict.fromkeys(t["arm"]for t in group):
            assert flag in control
            sub=[table[s,k,flag]for s in INNER]
            for t in sub:
                assert int(t["n"])==40*18*256 and int(t["seed"])==j
                assert all(t[h]==table[t["scene"],"joint","live"][h] for h in ("n","support","eligible","shared","examples"))
                for i in range(3):
                    assert sum(int(t[c+str(i)]) for c in ("tp","fp","fn","tn"))==int(t["support"])
            print(k,flag,*[round(mean(float(t[h])for t in sub),5)for h in
                  ("avg_precision","quality_ap","cause_macro","role_shift","opening_shift","x_mm")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--part",choices=("stereo","resolution","mechanism"),required=True)
    p.add_argument("--live",action="store_true")
    p.add_argument("--seed",choices=TRIALS,type=int,default=11)
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    d=root/"results"if root else PUBLIC
    if opt.part=="mechanism":
        mechanism(d,root,opt.seed)
    else:
        {"stereo":stereo,"resolution":resolution}[opt.part](d,root)
