"""Verify both preregistered second ETH3D panels directly from their numeric tables."""
from pathlib import Path
from statistics import mean
from itertools import product
import json
import sys
import re
from experiments.v3ag_audit import QUALITY
from experiments.v3bd_audit import read,close

ROOT=Path(__file__).resolve().parents[1]/"results"
FIRST=ROOT/"v3bi"
NEXT=ROOT/"v3bw"
SPECS={"cables_1":(1180,448816030,123165209),"cables_2":(98,36859907,12550270),
       "plant_1":(70,24623715,8131103),"plant_scene_1":(740,253054000,134000634),
       "sfm_garden":(674,358322384,158081606),"sfm_lab_room_2":(125,39727737,17818791)}
MODES=("known","sensor")
SEEDS=("11","29","47")
PLAIN=("compact","au4","ah4","plain4","pool4","mute4","au3","base","ordered_fit","predicted","go")
MULTI=("joint","plain","pool","external","sequential","half","stop","complete","mute","prior_outside")
CONTACT=("joint","common","relative","origin","plain","pool","external","mute","optical")
REGIONS=("round_add","round_complete","line_add","line_paired","across_paired","round_paired")
NATIVE={"au4":("au","joint"),"au3":("au","joint"),"plain4":("au","plain"),"pool4":("au","pool"),
        "mute4":("au","joint"),"ah4":("ah","joint")}
LOWER={"miss_pct","mae_cm","close_pct","distant_pct","lpips","r3_side_false_pct"}
METRICS=(*QUALITY,"close_pct","distant_pct","r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct")
PARAMS="8a0d03366b2f4635764a855e74258a1cfdac1ae6e9bdccbb9a2be1427aa5b074"


def key(r):
    return r["scene"],r["mode"],r["arm"]


def inputs():
    parts=read(FIRST/"inputs.csv")
    table={(q["sequence"],q["part"]):q for q in parts}
    track=read(FIRST/"tracks.csv")
    data={(q["scene"],q["mode"]):q for q in track}
    assert len(parts)==len(table)==len(data)==len(track)==12
    for s,(frames,mono,rgbd) in SPECS.items():
        for part,n in (("mono",mono),("rgbd",rgbd)):
            p=table[s,part]
            assert p["zip_crc"]=="verified" and int(p["bytes"])==n and int(p["frames"])==frames
            assert re.fullmatch("[0-9a-f]{64}",p["sha256"])
        for m in MODES:
            q=data[s,m]
            assert int(q["scheduled"])==len(range(0,frames,8))
            assert int(q["queries"])==len(range(4,frames,8))
            assert int(q["frames"])==frames and q["camera_count"]==q["written"]
            assert int(q["written"])+int(q["missing"])==int(q["scheduled"])
            assert all(q[k]==table[s,k]["sha256"] for k in ("mono","rgbd"))
            assert all(q[k]==table[s,"mono"][k]==table[s,"rgbd"][k] for k in ("height","width"))
            if m=="sensor":
                assert q["prefix_equal"]=="1" and int(q["stop"])==8*(frames//16)+1
    return data


def validate(primary):
    d=FIRST if primary else NEXT
    available=read(d/"models.csv")
    maps={key(q):q for q in available}
    misses=read(d/"missing.csv") if (d/"missing.csv").exists() else []
    unseen={key(r):r for r in misses}
    multi=MULTI if primary else CONTACT
    tasks=(*PLAIN,*(k+"_"+n for k in MULTI for n in SEEDS)) if primary else (
            *REGIONS,*(a+"_"+n for a in CONTACT for n in SEEDS))
    all_keys=set(product(SPECS,MODES,tasks))
    assert len(available)==len(maps) and len(misses)==len(unseen)
    assert (set(maps)|set(unseen))==all_keys and not set(maps)&set(unseen)
    assert len(all_keys)==(492 if primary else 396)
    records=inputs()
    controls=read(FIRST/"external.csv")
    old={key(r):r for r in read(FIRST/"models.csv")}
    native={(family,r["kind"]):r["parameters_sha"] for family in ("au","ah")
            for r in read(ROOT/f"v3aw/{family}_weights_11.csv")}
    learned={(stage,q["kind"],q["seed"]):q["final"] for stage in ("v3bl","v3bd","v3ah")
              for q in read(ROOT/stage/"models.csv")}
    for s,m in records:
        q=records[s,m]
        n=int(q["written"])
        events=[r for r in controls if r["scene"]==s and r["mode"]==m]
        assert events and [r["variant"] for r in events]==list(("primary","no_ba","low")[:len(events)])
        assert not any(int(r["accepted"]) for r in events[:-1])
        assert all(int(r["writes"])==n and r["params"]==PARAMS for r in events)
        last=events[-1]
        if last["accepted"]=="1":
            x=old[s,m,"go"]
            assert last["sha"]==x["model"] and last["variant"]==x["variant"]
            assert last["dropped"]=="0" and last["clock_exact"]=="1"
            assert last["keyframes"]==last["integrated"]==last["writes"]
            assert max(float(last[k]) for k in ("max_m","max_rad"))<1.e-6
        else:
            assert (s,m,"go") not in old and len(events)==3
        selected=[r for (i,j,k),r in maps.items() if i==s and j==m]
        if primary:
            assert len({q["camera"] for q in selected})==1
        if n>=(2 if primary else 7):
            for j in SEEDS:
                lock=("joint","stop","complete") if primary else CONTACT[:4]
                assert len({maps[s,m,a+"_"+j]["action"] for a in lock})==1
            names=[a+"_"+j for a in multi for j in SEEDS]
            if primary:
                names.extend(("base","ordered_fit","predicted"))
            for k in (("owner","features","points","bytes") if primary else ("candidates","support","points","bytes")):
                assert len({maps[s,m,a][k] for a in names})==1
            if not primary:
                for k in ("points","bytes","candidates","support","slots"):
                    assert len({maps[s,m,a][k] for a in REGIONS})==1
        for r in selected:
            a=r["arm"]
            assert r["sensor"]==q["sensor"] and r["track"]==q["track"] and r["writes"]==q["written"]
            assert r["planned"]==q["scheduled"]
            if a!="go":
                assert int(r["bytes"])==16*int(r["points"])+72
            if a in NATIVE:
                assert r["weights"]==native[NATIVE[a]]
            elif a in REGIONS:
                source=old[s,m,"au4"]
                assert r["bytes"]==source["bytes"] and r["origin"]==source["model"] and r["pose"]==source["pose"]
                assert int(r["slots"])>0 or r["origin"]==r["model"]
            elif a not in PLAIN:
                name,j=a.rsplit("_",1)
                if primary:
                    family="v3ah" if name=="prior_outside" else "v3bd"
                    kind="joint" if name in ("stop","complete","mute","prior_outside") else name
                else:
                    family="v3bl"
                    kind="joint" if name in ("common","relative","origin","mute") else name
                assert r["weights"]==learned[family,kind,j],(s,m,a)
    for (s,m,a),r in unseen.items():
        n=int(records[s,m]["written"])
        if primary:
            assert (a=="go" or n<2 or (n<7 and a in NATIVE and a!="ah4"))
        else:
            assert n<7
    return maps,misses,records,controls


def check(primary):
    maps,missing,records,events=validate(primary)
    d=FIRST if primary else NEXT
    scores=read(d/"scores.csv")
    data={key(r):r for r in scores}
    assert len(data)==len(scores) and set(data)==set(maps)
    master={key(r):r for r in read(FIRST/"scores.csv")}
    for label,r in data.items():
        s,m,a=label
        assert maps[label].items()<=r.items()
        q=records[s,m]
        assert int(r["planned_views"])==int(q["queries"])==int(r["missing_ref"])+int(r["views"])
        assert int(r["valid"])>0 and re.fullmatch("[0-9a-f]{64}",r["table"])
        baseline=master[s,m,"compact"]
        assert all(r[k]==baseline[k] for k in ("sensor","track","planned_views","missing_ref","views","valid","queries"))
        close(sum(float(r[k]) for k in ("close_pct","distant_pct","miss_pct","ok10_pct")),100.)
        if not primary:
            data0=master[s,m,"au4"]
            assert r["queries"]==data0["queries"]
    if not primary:
        for s,m in records:
            if (s,m,"joint_11") in data:
                data[s,m,"au4"]=master[s,m,"au4"]
    def variants(name):
        many=MULTI if primary else CONTACT
        return [name+"_"+j for j in SEEDS] if name in many else [name]

    macro=read(d/"summary.csv")
    assert len({(r["mode"],r["arm"]) for r in macro})==len(macro)
    for r in macro:
        q=[v for (s,m,a),v in data.items() if m==r["mode"] and a in variants(r["arm"])]
        assert len(q)==int(r["fields"]) and int(r["scenes"])==len({t["scene"] for t in q})
        assert sum(int(v["views"]) for v in q)==int(r["views"])
        for k in (*METRICS,"bytes"):
            vals=[float(t[k]) for t in q if t[k]]
            assert len(vals)==int(r[k+"_n"])
            if vals:
                close(r[k],mean(vals))
            else:
                assert r[k]==""

    def pairs(k,m,a,b):
        x,y=variants(a),variants(b)
        if len(y)==1:
            y=y*len(x)
        by={}
        for s in SPECS:
            trial=[]
            for i,j in zip(x,y,strict=True):
                p,q=data.get((s,m,i)),data.get((s,m,j))
                if p and q and p[k] and q[k]:
                    trial.append(float(p[k])-float(q[k]))
            if len(trial)==len(x):
                by[s]=trial
        return by
    rows=read(d/"paired.csv")
    output={}
    seen=set()
    for r in rows:
        m,a,b,k=r["mode"],r["method" if primary else "arm"],r["control"],r["metric"]
        assert k in METRICS and (m,a,b,k) not in seen
        seen.add((m,a,b,k))
        by=pairs(k,m,a,b)
        assert len(by)==int(r["n"]) and by
        direction=-1 if k in LOWER else 1
        seeds=[mean(ns) for ns in zip(*by.values(),strict=True)]
        differences={s:mean(ns) for s,ns in by.items()}
        for s in SPECS:
            if s in by:
                close(differences[s],r[s])
            else:
                assert not r[s]
        loo=[mean(v for s,v in differences.items() if s!=skip) for skip in by] if len(by)>1 else []
        close(r["min_seed"],min(seeds))
        close(r["max_seed"],max(seeds))
        if loo:
            close(r["min_omit"],min(loo))
            close(r["max_omit"],max(loo))
        delta=mean(differences.values())
        close(r["delta"],delta)
        wins=sum(v*direction>0. for v in differences.values())
        assert int(r["wins"])==wins
        joint=all(v*direction>0. for v in [delta,*seeds,*loo])
        output.setdefault(m,{}).setdefault(a+"-"+b,{})[k]=dict(n=len(by),wins=wins,delta=delta,uniform=joint,
                    positive=delta*direction>0.,min_seed=min(seeds),min_omit=min(loo,default=None))
    for m in MODES:
        for k,t in output[m].items():
            assert set(t).issuperset(QUALITY)
            t["eight"]=sum(t[u]["positive"] for u in QUALITY)
            t["robust_required"]=(t["ok10_pct"]["n"]==6 and t["ok10_pct"]["uniform"]
                                  and t["edge10_pct"]["positive"] and t["miss_pct"]["positive"])
    total={m:dict(writes=sum(int(r["written"]) for (s,b),r in records.items() if b==m),
        scheduled=sum(int(r["scheduled"]) for (s,b),r in records.items() if b==m),
        eligible=sum(int(master[s,m,"compact"]["views"]) for s in SPECS),
        attempted=sum(int(master[s,m,"compact"]["planned_views"]) for s in SPECS)) for m in MODES}
    return dict(fields=len(scores),unavailable=len(missing),readouts=sum(int(r["views"]) for r in scores),coverage=total,
       attempts=len(events),accepted=sum(int(q["accepted"]) for q in events),paired_rows=len(rows),contrasts=output)


if __name__=="__main__":
    assert __debug__ and sys.argv[1] in ("primary","secondary","inputs")
    arg=sys.argv[1]
    result=list(inputs().values()) if arg=="inputs" else check(arg=="primary")
    print(json.dumps(result,indent=2,allow_nan=False))
