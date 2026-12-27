"""Audit the finite camera commit, fixed predictions and final readouts using only released numbers."""
from collections import Counter
from itertools import product,permutations
from pathlib import Path
from statistics import mean
from hashlib import sha256
import csv
import gzip
import io
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1]/"results/v3ba"
SEEDS=(11,29,47)
KINDS=("joint","uniform","pool","outside","local")
SWITCHES=("mute","flat","displace","duplicate","uncoupled")
TOGGLES=("fixed","keep","no_birth","pose","mask","full_birth","retire","admit")
BASE=("old","union","checked_repair","cam1","cam2","cam3","cam4","clear","physical","physical0","physical_pose")
CUBE={(0,0,0):"union",(1,0,0):"pose",(0,1,0):"retire",(0,0,1):"admit",
      (0,1,1):"mask",(1,0,1):"keep",(1,1,0):"full_birth",(1,1,1):"joint"}
WINDOWS=(56,108,161,213,265,317,370,422)
DOMAINS={**{a:[f"{a}_{w}" for w in WINDOWS] for a in ("sensor","known")},
         **{f"sim{j}":[f"{c}_{j}" for c in ("still","clear","birth","move")] for j in (0,1)}}
PANEL=sum(DOMAINS.values(),[])
ARMS=(*BASE,*KINDS,*SWITCHES,*TOGGLES)
CORE=("ok10_pct","ok2_pct","edge10_pct","miss_pct","stable_damaged","front_repaired",
      "gap_repaired","close_pct","distant_pct","psnr","ssim","lpips")
OBJECTS=("thin_ok_pct","background_ok_pct","vacated_ok_pct","ghost_pct","introduced_ok_pct")


def label(a,s):
    return a if a in BASE else a+"_"+str(s)


def explain(values):
    if set(values)!=set(CUBE):
        raise ValueError("missing intervention")
    parts=[0.,0.,0.]
    for order in permutations(range(3)):
        z=[0,0,0]
        for i in order:
            start=values[tuple(z)]
            z[i]=1
            parts[i]+=(values[tuple(z)]-start)/6.
    effect=values[1,1,1]-values[0,0,0]
    assert abs(sum(parts)-effect)<1.e-8
    return dict(camera=parts[0],retirement=parts[1],admission=parts[2],change=effect)


def read(q):
    with q.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def fits(folder):
    def h(p):
        return sha256(p.read_bytes()).hexdigest()
    train=read(folder/"training.csv")
    models=read(folder/"models.csv")
    assert len(train)==288 and len(models)==15
    for s in SEEDS:
        group=[r for r in models if int(r["seed"])==s]
        assert [r["kind"] for r in group]==list(KINDS)
        assert all(len({r[k] for r in group})==1 for k in ("initial","code","table","order","parameters"))
        assert len({r["final"] for r in group})==5
    final={}
    for r in models:
        kind,s=r["kind"],int(r["seed"])
        assert int(r["parameters"])==42595592 and r["table"]==h(folder/"training.csv")
        path=folder/"curves"/f"{kind}_{s}.csv.gz"
        rows=gzip.decompress(path.read_bytes())
        assert sha256(rows).hexdigest()==r["curve"]
        steps=list(csv.DictReader(io.StringIO(rows.decode())))
        assert len(steps)==int(r["steps"])==864
        for i,row in enumerate(steps):
            assert int(row["step"])==i+1 and int(row["epoch"])==i//288
            assert float(row["temperature"])==(1.,.8,.6)[i//288]
            assert all(math.isfinite(float(row[k])) for k in
                       ("loss","gradient","probability","pose_cost","chosen_mm","best_mm"))
            assert float(row["best_mm"])<=float(row["chosen_mm"])+1.e-6
        for i in range(3):
            epoch=steps[i*288:(i+1)*288]
            desc=lambda v:(v["scene"],v["example"],v["change"],v["noise"])
            assert Counter(map(desc,epoch))==Counter(map(desc,train))
        final[kind,s]=r["final"]
    return final


def audit(folder):
    stages=fits(folder)
    def index(name):
        data=read(folder/(name+".csv"))
        z={(r["test"],r["arm"]):r for r in data}
        assert len(data)==len(z)
        return z
    inp={(r["test"],int(r["hypothesis"])):r for r in read(folder/"inputs.csv")}
    assert len(inp)==120
    m,c,b,p=(index(k) for k in ("maps","cases","readback","predictions"))
    assert set(m)==set(c)==set(b)=={(t,label(a,s)) for t in PANEL for a in ARMS for s in SEEDS}
    assert set(p)=={(t,label(a,s)) for t in PANEL for a in (*KINDS,*SWITCHES,"fixed") for s in SEEDS}
    for (test,a),x in p.items():
        item=m[test,a]
        j=int(x["selected"])
        assert stages[x["kind"],int(x["seed"])]==x["final"]
        assert x["input"]==inp[test,j]["inputs"] and j==int(item["hypothesis"])
        assert item["choice"] and sum(int(item[f"sites{k}"]) for k in range(4))==int(inp[test,j]["sites"])
        prob=[float(item[f"prob{k}"]) for k in range(5)]
        assert abs(sum(prob)-1.)<2.e-5 and min(prob)>=0.
        if a.startswith("fixed_"):
            assert j==0
        else:
            assert prob[j]==max(prob)
    unique=0
    accesses=0
    for (test,a),row in m.items():
        loc=test,row["copy_of"]
        assert m[loc]["sha"]==row["sha"] and b[loc]["table"]==b[test,a]["table"]
        assert row["parent"]==m[test,"union"]["sha"]
        assert row["bytes"]==m[test,"union"]["bytes"]
        if a!="checked_repair":
            r=inp[test,int(row["hypothesis"])]
            assert r["pose"]==row["pose"] and r["camera"]==row["camera"]
        q=c[test,a]
        assert b[test,a]["queries"]==b[test,"old"]["queries"]
        assert int(q["views"])==int(b[test,a]["valid_views"])
        if a==row["copy_of"]:
            unique+=1
            accesses+=int(q["views"])
        assert q["valid"]==c[test,"old"]["valid"]
        assert int(q["net"])==int(q["gained"])-int(q["harmed"])
        assert int(q["gained"])==int(q["filled_gap"])+int(q["repaired_front"])
        truth=int(q["originally_stable"])+int(q["net"])
        assert abs(100.*truth/int(q["valid"])-float(q["ok10_pct"]))<1.e-7
        for k in CORE+OBJECTS:
            if q[k]:
                assert math.isfinite(float(q[k]))
    assert unique==len({(test,r["sha"]) for (test,a),r in m.items()})
    for t,s in product(PANEL,SEEDS):
        j=m[t,label("joint",s)]
        u=m[t,"union"]
        for code,a in CUBE.items():
            r=m[t,label(a,s)]
            for i,key in enumerate(("pose","alpha_old","alpha_new")):
                assert r[key]==(j if code[i] else u)[key]
        assert m[t,label("no_birth",s)]["admitted"]=="0"
        assert m[t,label("fixed",s)]["pose"]==u["pose"]
    result={}
    for key,tests in DOMAINS.items():
        scenarios=list(product(tests,SEEDS))
        def get(a,t,s,k="ok10_pct"):
            return float(c[t,label(a,s)][k])
        def avg(a,k):
            values=[get(a,t,s,k) for t,s in scenarios if c[t,label(a,s)][k]]
            return mean(values) if values else None
        metrics=CORE+OBJECTS if key.startswith("sim") else CORE
        stats={a:{k:avg(a,k) for k in metrics} for a in ARMS}
        controls={}
        for a in ARMS:
            if a=="joint":
                continue
            differences={(t,s):get("joint",t,s)-get(a,t,s) for t,s in scenarios}
            by_case={t:mean(differences[t,s] for s in SEEDS) for t in tests}
            by_seed={s:mean(differences[t,s] for t in tests) for s in SEEDS}
            dist=[q for q in differences.values()]
            controls[a]=dict(pp=mean(dist),positive=sum(v>0 for v in dist),negative=sum(v<0 for v in dist),
                          changed_camera=sum(m[t,label(a,s)]["pose"]!=m[t,label("joint",s)]["pose"]
                                             for t,s in scenarios) if a!="checked_repair" else None,
                          changed_map=sum(m[t,label(a,s)]["sha"]!=m[t,label("joint",s)]["sha"] for t,s in scenarios),
                          by_case=by_case,by_seed=by_seed,
                          min_leave_one=min(mean(v for u,v in by_case.items() if u!=t) for t in tests))
        credit={}
        for metric in metrics:
            splits=[explain({x:get(a,t,s,metric) for x,a in CUBE.items()}) for t,s in scenarios
                    if c[t,"old"][metric]]
            if splits:
                credit[metric]={k:mean(q[k] for q in splits) for k in splits[0]}
        choices={a:dict(Counter(m[t,label(a,s)]["camera"] for t,s in scenarios))
                 for a in (*KINDS,"physical","mute","flat","displace")}
        result[key]=dict(means=stats,vs=controls,camera=choices,vs_union=credit)
    return dict(fits=len(stages),steps=864*len(stages),predictions=len(p),logical_maps=len(m),
                distinct_maps=unique,logical_views=sum(int(q["views"]) for q in c.values()),
                rendered_views=accesses,groups=result)


if __name__=="__main__":
    assert __debug__
    main=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
    print(json.dumps(audit(main),indent=2,allow_nan=False))
