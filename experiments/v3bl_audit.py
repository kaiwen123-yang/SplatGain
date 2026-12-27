"""Check 21 models, every scheduled training record and all three map domains without CUDA."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from statistics import mean
from math import isfinite
import csv
import gzip
import io
import sys
import json
from experiments.v3bd_audit import close,read

ROOT=Path(__file__).resolve().parents[1]/"results/v3bl"
SEEDS=("11","29","47")
KINDS=("joint","plain","pool","external","fixed","profile","optical")


def training():
    models=read(ROOT/"models.csv")
    older=ROOT.parent/"v3au"
    known={q["seed"]:q for q in read(older/"models.csv")}
    evidence=read(ROOT/"examples.csv")
    assert len(evidence)==144 and all(int(e["visible"])==12 and int(e["targets"])==6 for e in evidence)
    assert len({(q["scene"],q["example"]) for q in evidence})==144
    for r,p,q in zip(evidence,read(ROOT.parent/"v3ah/examples.csv"),read(older/"inputs.csv"),strict=True):
        assert r.items()>=p.items() and r["source"]==q["parent"]==p["sha"]
        assert r["ray_table"]==q["table"]
        assert 0.<float(r["determinant_min"])<=1.<=float(r["determinant_max"])
        assert 0<=int(r["old_contact"])<=int(r["prior_active"])
        assert 0<=int(r["new_contact"])<=int(r["new_active"])
    expected={(k,s) for k in KINDS for s in SEEDS}
    assert len(models)==len({r["final"] for r in models})==21
    assert {(r["kind"],r["seed"]) for r in models}==expected
    data=sha256((ROOT/"examples.csv").read_bytes()).hexdigest()
    history=[]
    for r in models:
        a,s=r["kind"],r["seed"]
        assert r["inputs"]==data
        assert all(r[k]==known[s][k] for k in ("initial","order","parameters","steps"))
        blob=gzip.decompress((ROOT/"curves"/(a+"_"+s+".csv.gz")).read_bytes())
        assert sha256(blob).hexdigest()==r["curve"]
        values=list(csv.DictReader(io.StringIO(blob.decode())))
        assert len(values)==int(r["steps"])==432
        with gzip.open(older/"curves"/("joint_"+s+".csv.gz"),"rt") as f:
            previous=list(csv.DictReader(f))
        for i,(v,w) in enumerate(zip(values,previous,strict=True)):
            assert all(v[k]==w[k] for k in ("step","scene","example","epoch","temperature","lr"))
            assert i+1==int(v["step"]) and all(isfinite(float(t)) for k,t in v.items() if k!="scene")
            assert (float(v["feedback"])==0.)==(a in ("fixed","optical"))
        history.append(dict(kind=a,seed=s,final_epoch_loss=mean(float(q["loss"]) for q in values[-144:]),
                 final_feedback=mean(float(q["feedback"]) for q in values[-144:])))
    return dict(inputs=len(evidence),trained=len(models),steps=len(models)*432,
               contacts={k:sum(int(r[k]) for r in evidence)
                         for k in ("old_contact","prior_active","new_contact","new_active")},training=history)


def repeat():
    reports=read(ROOT/"repeats.csv")
    assert len(reports)==len({(t["scene"],t["seed"],t["setting"],t["repeat"]) for t in reports})==288
    models={r["seed"]:r["final"] for r in read(ROOT/"models.csv") if r["kind"]=="joint"}
    contrast={}
    for setting in ("ordinary","deterministic"):
        result=[]
        for scene in ("1_desk","1_desk2","1_room","1_xyz"):
            for seed in SEEDS:
                panel=[x for x in reports if (x["scene"],x["seed"],x["setting"])==(scene,seed,setting)]
                assert [int(x["repeat"]) for x in panel]==list(range(12))
                assert all(x["model"]==models[seed] for x in panel)
                for x in panel:
                    assert (x["action"]!=panel[0]["action"])==(int(x["changed"])>0)
                    assert (x["pose"]!=panel[0]["pose"])==(float(x["max_motion_coordinate"])>0.)
                    assert float(x["max_gap"])<=2.*float(x["max_finite_score"])+1.e-5
                result+=panel[1:]
        contrast[setting]=dict(comparisons=len(result),regions=sum(int(x["total"]) for x in result),
            affected=sum(int(x["changed"])>0 for x in result),changed=sum(int(x["changed"]) for x in result),
            gap=max(float(x["max_gap"]) for x in result),motion=max(float(x["max_motion_coordinate"]) for x in result))
    return contrast


def deliveries():
    def label(r):
        return (r["mode"],r["scene"],r["method"],r["seed"])
    weights={(str(d),q["kind"],q["seed"]):q["final"] for d in ("v3bl","v3au","v3ah")
                for q in read(ROOT.parent/d/"models.csv")}
    maps=read(ROOT/"maps.csv")
    scores=read(ROOT/"scores.csv")
    row={label(r):r for r in scores}
    inputs={label(r):r for r in maps}
    assert len(maps)==len(scores)==len(row)==804 and row.keys()==inputs.keys()
    assert sum(int(r["views"]) for r in scores)==16281
    means=read(ROOT/"summary.csv")
    pairs=read(ROOT/"paired.csv")
    assert len(means)==81 and len(pairs)==78
    fields=list(means[0])[3:]
    for (m,s,k,j),r in inputs.items():
        baseline=inputs[m,s,"base","0"]
        assert all(r[t]==baseline[t] for t in ("track","camera","sensor","field","features","points","bytes",
                   "writes","support","error","precision","optical","incidence","indices"))
        assert r["optical_cameras"]==r["applied"]
        q=row[m,s,k,j]
        assert q["map_id"]==r["map_id"]
        close(int(q["net"]),int(q["gained"])-int(q["harmed"]))
        close((float(q["ok10_pct"])-float(row[m,s,"base","0"]["ok10_pct"]))*int(q["valid"])/100,int(q["net"]))
        if j=="0":
            assert not r["model"]
            continue
        prior="v3au" if k.startswith("ray_") else "v3ah" if k=="prior_outside" else "v3bl"
        assert r["model"]==weights[prior,k if k in KINDS else "joint",j]
        joint=inputs[m,s,"joint",j]
        if k in ("fixed_pose","anchor_pose","zero_pose"):
            assert r["assignment"]==joint["assignment"]
        if k=="no_return":
            assert r["applied"]==joint["applied"]
    for r in means:
        group=[x for x in scores if x["mode"]==r["mode"] and x["method"]==r["arm"]]
        assert len(group)==int(r["fields"]) and len(group) in (4,12)
        for k in fields:
            close(mean(float(q[k]) for q in group),r[k])
    contrasts={}
    for r in pairs:
        domain,arm=r["mode"],r["control"]
        delta={}
        for (m,s,k,j),q in row.items():
            if domain!=m or k!="joint":
                continue
            p=row.get((m,s,arm,j),row.get((m,s,arm,"0")))
            delta[s,j]={v:float(q[v])-float(p[v]) for v in fields}
        assert len(delta)==12
        scenes={s:mean(v["ok10_pct"] for (a,j),v in delta.items() if a==s) for s in sorted({z[0] for z in delta})}
        seed={"seed"+j:mean(v["ok10_pct"] for (a,b),v in delta.items() if b==j) for j in SEEDS}
        means0={k:mean(v[k] for v in delta.values()) for k in fields}
        for k,v in {**scenes,**seed,**means0}.items():
            close(r[k],v)
        ok=means0["ok10_pct"]>0 and means0["edge10_pct"]>=0 and means0["miss_pct"]<=0
        ok=ok and min(seed.values())>0 and sum(x>0 for x in scenes.values())>=3
        assert ok==bool(int(r["passed"]))
        contrasts.setdefault(domain,{})[arm]=dict(delta=means0,wins=sum(v["ok10_pct"]>0 for v in delta.values()),
                  minimum_seed=min(seed.values()),minimum_omit=min(mean(v for s,v in scenes.items() if s!=a)
                  for a in scenes),passed=ok)
    return dict(maps=len(maps),views=sum(int(x["views"]) for x in scores),comparisons=contrasts)


if __name__=="__main__":
    assert __debug__
    print(json.dumps({"training":training,"delivery":deliveries,"repeat":repeat}[sys.argv[1]](),indent=2,allow_nan=False))
