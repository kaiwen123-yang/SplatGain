"""Check all twenty-one fixed-decision field interventions from public tables."""
from pathlib import Path
from statistics import mean
import json
from experiments.v3ag_audit import QUALITY,LOWER,SCENES
from experiments.v3bd_audit import read,close

ROOT=Path(__file__).resolve().parents[1]/"results/v3bz"
TUM=("raw","bk_bearing","bn_direct","bs_symmetric")
PROFILES=("full","replace","five","cdf","cdf_one","cdf_many","cdf_only","cdf_notail","cdf_even","cdf_front",
          "cdf_narrow","cdf_wide","cdf_light","cdf_heavy","cdf_peak","cdf_width","cdf_tint",
          "cdf_short","cdf_cautious","cdf_depth","cdf_fast")
MODES=(*TUM,"scanner","eth")


def identities():
    source=ROOT.parent
    records=read(ROOT/"maps.csv")
    fields={(q["mode"],q["scene"],q["arm"]):q for q in records}
    assert len(fields)==len(records)==588
    assert len({(q["executable"],q["weights"],q["model"]) for q in records})==1
    cases={}
    for m,folder,tag,kind in (("raw","v3bk","raw","maps"),("bk_bearing","v3bk","bearing","maps"),
            ("bn_direct","v3bn","direct","maps"),("bs_symmetric","v3bs","symmetric","maps"),
            ("scanner","v3bx","main","maps"),("eth","v3av/paired","sensor","models")):
        refs={q["scene"]:q for q in read(source/folder/(kind+".csv")) if q["arm"]=="au4" and q["mode"]==tag}
        assert len(refs)==(4 if m in TUM else 6)
        if m in TUM:
            assert set(refs)==set(SCENES)
        cases[m]=tuple(refs)
        for s,v in refs.items():
            bank=[fields[m,s,a] for a in PROFILES]
            for k in ("sensor","camera","poses","source","owner","action","writes","points","bytes",
                      "old","active_before","log"):
                assert len({q[k] for q in bank})==1
            assert all(bank[0][k]==v[k] for k in ("sensor","camera","points","writes","owner"))
            assert int(bank[0]["bytes"])==int(v["points"])*16+72
            assert int(bank[0]["changed"])==0
            assert all(0<=int(q["active"])<=int(q["active_before"])<=int(q["points"])-int(q["old"]) for q in bank)
            for q in bank:
                assert all(0<=int(q[k])<=int(q["changed"])<=int(q["points"]) for k in ("peak","width","rgb"))
        assert sum(int(fields[m,s,"full"]["writes"]) for s in refs)==(418 if m in TUM else 132 if m=="scanner" else 449)
    return fields,cases


def audit():
    fields,cases=identities()
    table=read(ROOT/"scores.csv")
    qs={(r["mode"],r["scene"],r["arm"]):r for r in table}
    assert set(qs)==set(fields) and len(table)==len(qs)
    for (m,s,a),q in qs.items():
        ref=qs[m,s,"full"]
        assert all(q[k]==ref[k] for k in ("views","queries","valid","r3_count","r7_count"))
        assert fields[m,s,a]["field"]==q["field"]
        close(sum(float(q[k]) for k in ("miss_pct","close_pct","distant_pct","ok10_pct")),100.)
    main=read(ROOT/"summary.csv")
    assert len(main)==126
    metrics=[k for k in main[0] if k+"_n" in main[0]]
    assert set(QUALITY)<=set(metrics)
    contrasts={}
    for r in main:
        m,a=r["mode"],r["arm"]
        subset=[qs[m,s,a] for s in cases[m]]
        assert int(r["scenes"])==len(subset) and int(r["views"])==sum(int(q["views"]) for q in subset)
        for k in metrics:
            values=[float(q[k]) for q in subset if q[k]!=""]
            assert len(values)==int(r[k+"_n"])
            if values:
                close(r[k],mean(values))
            else:
                assert r[k]==""
        outcome={}
        for ctrl in ("full","replace"):
            record={}
            for k in metrics:
                d={s:float(qs[m,s,a][k])-float(qs[m,s,ctrl][k]) for s in cases[m]
                   if qs[m,s,a][k] and qs[m,s,ctrl][k]}
                if not d:
                    continue
                sign=-1 if k in (*LOWER,"r3_side_false_pct","capped_cm") else 1
                omission=[mean(x for c,x in d.items() if c!=s) for s in d] if len(d)>1 else []
                record[k]=dict(delta=mean(d.values()),wins=sum(v*sign>0. for v in d.values()),
                         n=len(d),better=mean(d.values())*sign>0.,omit_worst=min((x*sign for x in omission),default=None))
            required=("ok10_pct","ok2_pct","edge10_pct","close_pct")
            pass_geo=all(record[k]["better"] for k in required) and record["miss_pct"]["delta"]<=0.
            outcome[ctrl]=dict(pass_geometry=pass_geo,eight=sum(record[k]["better"] for k in QUALITY),
                               changes=record)
        contrasts.setdefault(m,{})[a]=outcome
    return dict(fields=len(fields),views=sum(int(r["views"]) for r in table),scenes=cases,
        primary={m:contrasts[m]["cdf"] for m in MODES},
        passed={m:[a for a in PROFILES if all(t["pass_geometry"] for t in contrasts[m][a].values())] for m in MODES},
        screen={m:{a:{b:[v["pass_geometry"],v["eight"]] for b,v in t.items()} for a,t in block.items()}
                for m,block in contrasts.items()})


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),indent=2,allow_nan=False))
