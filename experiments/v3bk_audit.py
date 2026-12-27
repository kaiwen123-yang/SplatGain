"""Recompute the camera and system contrasts directly from public receipts."""
from pathlib import Path
from statistics import mean
from hashlib import sha256
import json
from experiments.v3bd_audit import read,close
from experiments.v3ag_audit import SCENES,QUALITY,LOWER

ROOT=Path(__file__).resolve().parents[1]/"results/v3bk"
MODES=("raw","pinhole","pair","metric","long","stiff","intrinsic","bearing")
ARMS=("au4","compact","go","mute4","pool4","plain4")


def audit():
    graphs=read(ROOT/"graphs.csv")
    assert len(graphs)==4
    for q in graphs:
        assert int(q["matches"])==int(q["observations"])-int(q["landmarks"])+int(q["conflicts"])+int(q["cycles"])
        assert int(q["long"])<=int(q["landmarks"]) and int(q["frames"])>=int(q["writes"])
    steps=read(ROOT/"steps.csv")
    assert len(steps)==336 and all(float(r["before"])>=float(r["after"]) for r in steps)
    panels=read(ROOT/"tracks.csv")
    returned=read(ROOT/"returned.csv")
    assert len(panels)==len(returned)==32
    rows=read(ROOT/"maps.csv")
    results=read(ROOT/"scores.csv")
    checks=read(ROOT/"pose_check.csv")
    summary=read(ROOT/"summary.csv")
    key=lambda r:(r["scene"],r["mode"],r["arm"])
    maps={key(q):q for q in rows}
    values={key(q):q for q in results}
    pos={key(q):q for q in checks}
    assert (len(rows),len(maps),len(values),len(pos))==(192,192,192,160)
    assert sum(int(r["views"]) for r in results)==3888
    for r in rows:
        assert r["map_id"]==values[key(r)]["map_id"]
        if r["arm"]!="go":
            assert int(r["output_bytes"])==72+int(r["points"])*16
    overall=read(ROOT.parent/"v3aw/paired/raw_times.csv")
    for g in graphs:
        s=g["scene"]
        assert g["sensor"]==next(r["sensor"] for r in overall if r["scene"]==s)
        assert len({(r["valid"],r["views"]) for r in results if r["scene"]==s})==1
        assert len({(p["planned"],p["valid"]) for p in checks if p["scene"]==s})==1
        for m in MODES:
            p,=[q for q in panels if (q["scene"],q["mode"])==(s,m)]
            v,=[q for q in returned if (q["scene"],q["mode"])==(s,m)]
            assert v["rows"]==p["writes"]==g["writes"] and v["input_sha"]==p["camera"]
            assert v["clock_exact"]=="1" and max(float(v["max_m"]),float(v["max_rad"]))<1.e-6
            assert p["graph"]==g["graph"] and p["sensor"]==g["sensor"]
            history=[q for q in steps if q["scene"]==s and q["mode"]==m]
            assert [int(q["iteration"]) for q in history]==list(range(int(p["steps"])))
            assert sum(float(q["step"])>0 for q in history)==int(p["accepted"])
            for a in ARMS:
                field=maps[s,m,a]
                assert all(field[k]==p[k] for k in ("camera","sensor","writes"))
                assert field["clock"]==p["track"]
                if a not in ("compact","go"):
                    assert all(field[k]==maps[s,m,"au4"][k] for k in ("points","owner","source","output_bytes"))
    assert len(summary)==len(MODES)*len(ARMS)
    metrics=list(summary[0])[2:]
    for r in summary:
        group=[values[s,r["mode"],r["arm"]] for s in SCENES]
        for k in metrics:
            close(r[k],mean(float(q[k]) for q in group if q[k]))
    contrasts={}
    def test(left,right):
        group={}
        for k in metrics:
            diff={s:float(values[s,*left][k])-float(values[s,*right][k]) for s in SCENES
                  if values[s,*left][k] and values[s,*right][k]}
            sign=-1 if k in LOWER or k=="r3_side_false_pct" else 1
            group[k]=dict(delta=mean(diff.values()),wins=sum(sign*x>0 for x in diff.values()),
                          min_signed_omission=min(mean(sign*t for s,t in diff.items() if s!=skip)
                                             for skip in diff) if len(diff)>1 else None,scenes=diff)
        group["quality_mean"]=all(group[k]["delta"]*(-1 if k in LOWER else 1)>0 for k in QUALITY)
        group["quality_omit"]=all(group[k]["min_signed_omission"]>0 for k in QUALITY)
        return group
    for m in MODES:
        contrasts[m]={"vs_"+a:test((m,"au4"),(m,a)) for a in ARMS[1:]}
        if m!="raw":
            for a in ("au4","go","compact"):
                contrasts[m][a+"_change"]=test((m,a),("raw",a))
    return dict(graphs=len(graphs),tracks=len(panels),writes=sum(int(q["writes"]) for q in graphs),
                returns=sum(int(q["rows"]) for q in returned),scores=len(values),
                views=sum(int(q["views"]) for q in results),comparisons=contrasts)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),indent=2,allow_nan=False))
