"""Check all numerical and structural controls in the relative-camera test."""
import json
from pathlib import Path
from statistics import mean
from experiments.v3bd_audit import read,close
from experiments.v3ag_audit import SCENES

ROOT=Path(__file__).resolve().parents[1]/"results/v3br"
SEEDS=("11","29","47")
ACTIONS=("origin","common","joint","relative","centered","reverse","half","double")
OTHERS=("plain","pool","external","profile","mute","optical","prior_outside","ray_outside")
VIEWS=("raw","fixed","pinhole","bearing","direct")


def audit():
    fields=read(ROOT/"maps.csv")
    scores=read(ROOT/"scores.csv")
    groups=read(ROOT/"summary.csv")
    tests=read(ROOT/"paired.csv")
    W={(family,r["kind"],r["seed"]):r["final"] for family in ("v3ah","v3au","v3bl")
       for r in read(ROOT.parent/family/"models.csv")}
    assert len(fields)==len(scores)==980 and len(groups)==85 and len(tests)==80
    assert sum(int(x["views"]) for x in scores)==19845
    index=lambda r:(r["mode"],r["scene"],r["method"],r["seed"])
    f={index(q):q for q in fields}
    table={index(q):q for q in scores}
    assert len(f)==len(table)==980 and set(f)==set(table)
    for m in VIEWS:
        assert sum(int(f[m,s,"base","0"]["writes"]) for s in SCENES)==(399 if m=="fixed" else 418)
        for s in SCENES:
            control=f[m,s,"base","0"]
            ref=table[m,s,"base","0"]
            for k in SEEDS:
                assert len({f[m,s,a,k]["assignment"] for a in ACTIONS})==1
                for a in (*ACTIONS,*OTHERS):
                    r=f[m,s,a,k]
                    q=table[m,s,a,k]
                    assert r["map_id"]==q["map_id"] and r["applied"]==r["optical_cameras"]
                    assert all(r[t]==control[t] for t in ("sensor","track","camera","points","bytes","field",
                                                        "candidates","features","support","error","precision","ray"))
                    family={"ray_outside":"v3au","prior_outside":"v3ah"}.get(a,"v3bl")
                    name=a if a in ("plain","pool","external","profile","optical") else "joint"
                    assert r["model"]==W[family,name,k]
                    if a in ACTIONS:
                        assert int(r["shifted_actions"])==0
                    assert q["views"]==ref["views"] and q["valid"]==ref["valid"]
                    assert int(q["net"])==int(q["gained"])-int(q["harmed"])
                    close(int(q["net"]),(float(q["ok10_pct"])-float(ref["ok10_pct"]))*int(q["valid"])/100.)
                magnitude=float(f[m,s,"relative",k]["relative_norm"])
                assert float(f[m,s,"origin",k]["relative_norm"])==0.
                for z,w in (("half",.5),("double",2.),("reverse",1.)):
                    assert abs(float(f[m,s,z,k]["relative_norm"])-w*magnitude)<1.e-4
    metrics=list(groups[0])[3:]
    for g in groups:
        q=[r for r in scores if r["mode"]==g["mode"] and r["method"]==g["arm"]]
        assert int(g["fields"])==len(q)
        for k in metrics:
            close(g[k],mean(float(p[k]) for p in q))
    comparison={}
    for t in tests:
        m,a=t["mode"],t["control"]
        def diff(s,k,metric):
            return float(table[m,s,"relative",k][metric])-float(table[m,s,a,k if a!="base" else "0"][metric])
        changes={metric:mean(diff(s,k,metric) for s in SCENES for k in SEEDS) for metric in metrics}
        seeds={"seed"+k:mean(diff(s,k,"ok10_pct") for s in SCENES) for k in SEEDS}
        by_scene={s:mean(diff(s,k,"ok10_pct") for k in SEEDS) for s in SCENES}
        for k,v in {**changes,**seeds,**by_scene}.items():
            close(v,t[k])
        good=changes["ok10_pct"]>0 and changes["edge10_pct"]>=0 and changes["miss_pct"]<=0
        good=good and min(seeds.values())>0 and sum(t0>0 for t0 in by_scene.values())>=3
        assert int(t["passed"])==int(good)
        omit=min(mean(v for q,v in by_scene.items() if q!=s) for s in SCENES)
        comparison.setdefault(m,{})[a]=dict(delta=changes,min_seed=min(seeds.values()),min_omit=omit,
                wins=sum(diff(s,k,"ok10_pct")>0 for k in SEEDS for s in SCENES),passed=good)
    # Four interventions with common structure estimate the interaction without counting it twice.
    crossed={}
    for m in VIEWS:
        values={}
        for metric in metrics:
            def value(a):
                return mean(float(table[m,s,a,k][metric]) for s in SCENES for k in SEEDS)
            O,C,J,R=[value(a) for a in ("origin","common","joint","relative")]
            interaction=J-C-R+O
            direct=C-O+.5*interaction
            action=R-O+.5*interaction
            close(direct+action,J-O)
            values[metric]=dict(shared=direct,chosen=action,interaction=interaction,total=J-O)
        crossed[m]=values
    return dict(traces=len(fields),control_groups=60,views=sum(int(t["views"]) for t in scores),
                tests=comparison,crossed=crossed)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),indent=2,allow_nan=False))
