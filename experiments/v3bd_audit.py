"""Independent accounting of training archives, response probe, and optional full-map intervention."""
from pathlib import Path
from hashlib import sha256
import csv
import gzip
import io
import json
import math
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[1]/"results/v3bd"
KINDS=("joint","plain","pool","external","sequential","half")
SEEDS=("11","29","47")


def read(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def close(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1.e-8,rel_tol=1.e-8),(a,b)


def training(root):
    inputs=read(root/"examples.csv")
    probes=read(root/"training_probe.csv")
    prev=root.parent/"v3ah"
    assert len(inputs)==144 and len(probes)==1152
    for a,b in zip(inputs,read(prev/"examples.csv"),strict=True):
        assert b.items()<=a.items()
        assert a["parent"]==b["sha"] and float(a["error"])<1.e-3
    summary={}
    for method in ("adaptive","joint"):
        data=[q for q in probes if q["policy"]==method]
        assert len(data)==576
        for r in inputs:
            q=[v for v in data if (v["scene"],v["example"])==(r["scene"],r["example"])]
            assert [v["experiment"] for v in q]==["off","half","on","forecast"]
            assert len({v["action"] for v in q})==1
            if method=="adaptive":
                assert r["all_actions"]==q[0]["action"]
            slope=float(q[0]["slope"])
            curvature=float(q[0]["curvature"])
            predicted=max(0.,min(1.,-slope/curvature))
            assert curvature>0.
            assert abs(float(q[-1]["response"])-predicted)<1.e-6
            for item in q:
                z=float(item["response"])
                assert abs(float(item["change"])-(slope*z+.5*curvature*z*z))<.02
        name=[q for q in data if q["experiment"]=="forecast"]
        table={tag:[float(q["loss"]) for q in data if q["experiment"]==tag]
               for tag in ("off","half","on","forecast")}
        summary[method]=dict(fraction=mean(float(t["response"]) for t in name),
              full=sum(float(t["response"])==1. for t in name),
              losses={k:mean(v) for k,v in table.items()},
              wins_vs_off={k:sum(a<b for a,b in zip(v,table["off"],strict=True)) for k,v in table.items()})
    bank=read(root/"models.csv")
    ref={q["seed"]:q for q in read(prev/"models.csv")}
    assert len(bank)==18
    assert {(v["seed"],v["kind"]) for v in bank}=={(s,k) for s in SEEDS for k in KINDS}
    assert len({v["final"] for v in bank})==18
    sig=sha256((root/"examples.csv").read_bytes()).hexdigest()
    steps=0
    for r in bank:
        assert r["inputs"]==sig and all(r[k]==ref[r["seed"]][k] for k in ("initial","parameters","order","steps"))
        p=root/"curves"/(r["kind"]+"_"+r["seed"]+".csv.gz")
        payload=gzip.decompress(p.read_bytes())
        assert sha256(payload).hexdigest()==r["curve"]
        logs=list(csv.DictReader(io.StringIO(payload.decode())))
        assert len(logs)==int(r["steps"])==432
        original=prev/"curves"/("joint_"+r["seed"]+".csv.gz")
        with gzip.open(original,"rt") as f:
            before=list(csv.DictReader(f))
        for i,(a,b) in enumerate(zip(logs,before,strict=True)):
            assert all(a[k]==b[k] for k in ("epoch","scene","example","lr","temperature"))
            assert int(a["step"])==i+1 and math.isfinite(float(a["gradient"]))
            steps+=1
    return dict(models=len(bank),steps=steps,frozen_inputs=len(inputs),probe_rows=len(probes),training=summary)


def deliveries(root):
    fits={(r["kind"],r["seed"]):r["final"] for r in read(root/"models.csv")}
    prior={(r["kind"],r["seed"]):r["final"] for r in read(root.parent/"v3ah/models.csv")}
    maps=read(root/"maps.csv")
    scores=read(root/"scores.csv")
    groups=read(root/"summary.csv")
    pairs=read(root/"paired.csv")
    key=lambda q:(q["mode"],q["scene"],q["method"],q["seed"])
    fields={key(q):q for q in maps}
    records={key(q):q for q in scores}
    assert len(fields)==len(maps)==len(scores)==520 and set(fields)==set(records)
    assert sum(int(x["views"]) for x in scores)==10530
    metrics=tuple(list(groups[0])[3:])
    controls={}
    for k,v in fields.items():
        mode,s,m,seed=k
        r=records[k]
        base=fields[mode,s,"base","0"]
        assert v["map_id"]==r["map_id"] and v["optical_cameras"]==v["applied"]
        assert all(base[a]==v[a] for a in ("poses" if "poses" in v else "camera","sensor","field",
                                           "candidates","features","writes","bytes","track"))
        assert r["valid"]==records[mode,s,"base","0"]["valid"]
        if seed!="0":
            weights=prior if m.startswith("prior_") else fits
            name=m.removeprefix("prior_")
            assert v["model"]==weights.get((name,seed),weights["joint",seed])
            if m in ("stop","complete","stationary"):
                assert v["assignment"]==fields[mode,s,"joint",seed]["assignment"]
            if m in ("joint","plain","pool","external"):
                close(v["used"],v["forecast"])
        close(int(r["gained"])-int(r["harmed"]),r["net"])
        close((float(r["ok10_pct"])-float(records[mode,s,"base","0"]["ok10_pct"]))*int(r["valid"])/100.,r["net"])
    for g in groups:
        subset=[r for r in scores if r["mode"]==g["mode"] and r["method"]==g["arm"]]
        assert len(subset)==int(g["fields"])
        for k in metrics:
            close(g[k],mean(float(r[k]) for r in subset))
    for v in pairs:
        method,domain=v["control"],v["mode"]
        subset=[r for r in scores if r["mode"]==domain and r["method"]=="joint"]
        deltas={}
        for x in subset:
            s,k=x["scene"],x["seed"]
            y=records.get((domain,s,method,k),records.get((domain,s,method,"0")))
            deltas[s,k]={q:float(x[q])-float(y[q]) for q in metrics}
        assert len(deltas)==12
        direction={q:mean(d[q] for d in deltas.values()) for q in metrics}
        by_scene={s:mean(q["ok10_pct"] for (j,_),q in deltas.items() if j==s)
                  for s in sorted(set(k[0] for k in deltas))}
        by_seed={seed:mean(q["ok10_pct"] for (_,k),q in deltas.items() if k==seed) for seed in SEEDS}
        for k,z in {**direction,**by_scene,**{"seed"+k:b for k,b in by_seed.items()}}.items():
            close(v[k],z)
        passed=direction["ok10_pct"]>0 and direction["edge10_pct"]>=0 and direction["miss_pct"]<=0
        passed=passed and sum(z>0 for z in by_scene.values())>=3 and min(by_seed.values())>0
        assert passed==bool(int(v["passed"]))
        controls.setdefault(domain,{})[method]=dict(delta=direction,wins=sum(q["ok10_pct"]>0 for q in deltas.values()),
             leave_one_min=min(mean(b for t,b in by_scene.items() if t!=s) for s in by_scene),passed=passed)
    fractions={}
    for mode in ("raw","fixed"):
        for choice in ("joint","prior_joint","predicted"):
            r=[float(q["forecast"]) for q in maps if q["mode"]==mode and q["method"]==choice]
            fractions[mode+"_"+choice]=[min(r),mean(r),max(r)]
    return dict(fields=len(fields),comparisons=controls,forecast_min_mean_max=fractions)


if __name__=="__main__":
    assert __debug__
    op={"training":training,"deliveries":deliveries}[sys.argv[1]]
    print(json.dumps(op(ROOT),indent=2,allow_nan=False))
