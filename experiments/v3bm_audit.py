"""Verify direct and transposed products separately from actual cold-start measurements."""
from pathlib import Path
from unittest.mock import patch
from statistics import median
import csv
import json
import sys
from experiments import v3ag_audit as earlier
from experiments.v3bm_plan import CONFIG,PACKED,WARM,PROGRAMS,ORDER

ROOT=Path(__file__).resolve().parents[1]/"results/v3bm"


def read(file):
    with file.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def numeric(root):
    tests=read(root/"numerics.csv")
    assert len(tests)==5
    assert {int(x["percent"]) for x in tests}>={0,100}
    for r in tests:
        assert int(r["rows"])<=int(r["frames"])**2*int(r["width"])
        assert float(r["max_scaled_error"])<2.e-7 and float(r["adjoint_difference"])<.001
    return dict(cases=len(tests),largest=max(int(r["rows"]) for r in tests),
                relative=max(float(r["max_scaled_error"]) for r in tests),
                adjoint=max(float(r["adjoint_difference"]) for r in tests))


def audit(p):
    pilot=p.name=="probe"
    pre="" if pilot else "raw_"
    times=read(p/(pre+"times.csv"))
    details=read(p/(pre+"details.csv"))
    checks=read(p/"compared.csv")
    def key(r):
        return r["scene"],r["rep"],r["arm"]
    index={key(x):x for x in times}
    meta={key(v):v for v in details}
    moves={key(v):v for v in checks}
    groups=sorted({key(q)[:2] for q in times})
    assert len(groups)==(2 if pilot else 12)
    assert len(index)==len(times)==len(groups)*len(PROGRAMS if pilot else ORDER)
    assert len(meta)==len(details)==len(moves)==len(checks)==len(groups)*len(PROGRAMS)
    assert len({q["mapper"] for q in times if q["arm"] in PROGRAMS and q["arm"]!="old"})==1
    assert len({q["tracker"] for q in times})==1
    assert len({q["model"] for q in details})==1
    for q in times:
        F,G,W,O=[float(q[k]) for k in ("track_s","worker_s","process_s","overlap_s")]
        assert W+1.e-7>=F+G-O and 0.<=O<min(F,G)
        assert abs(G-O-float(q["map_s"]))<1.e-7
        a=q["arm"]
        if a not in PROGRAMS:
            assert a in ("go","compact") and O==0.
            continue
        data=meta[key(q)]
        trial=moves[key(q)]
        assert float(trial["max_pose"])<.002 and float(trial["mean_center_um"])<250.
        assert data["profile"]==CONFIG[a][3] and data["stride"]=="4"
        assert (data["deferred"]=="1")==(O>0.)==CONFIG[a][1]
        assert (data["paged"]=="1")==CONFIG[a][2]
        assert (data["packed"]=="1")== (a in PACKED) == (int(data["links"])>0)
        assert (float(data["warm_s"])>0.)==(a in WARM)
        assert 0.<=float(data["warm_s"])<=float(data["init_s"])<=float(data["prepared_s"])<=G
        assert data["parameters"]=="42653202" and data["seed"]=="11" and data["messages"]=="66"
        assert all(q[t]==data[t] for t in ("sensor","camera","map_id","writes","points","output_bytes"))
        assert int(data["output_bytes"])==72+16*int(q["points"])
    for s,r in groups:
        cohort=[meta[s,r,a] for a in PROGRAMS]
        for k in ("sensor","camera","source","owner","points","model","weights","old","ray_hits"):
            assert len({x[k] for x in cohort})==1
        assert moves[s,r,"old"]["action_equal"]=="1"
        assert all(int(moves[s,r,a]["action_equal"])==int(meta[s,r,a]["action"]==meta[s,r,"old"]["action"])
                   for a in PROGRAMS)
    summaries={}
    for a in (PROGRAMS if pilot else ORDER):
        subset=[q for q in times if q["arm"]==a]
        by_scene={s:[q for q in subset if q["scene"]==s] for s in sorted(set(q["scene"] for q in subset))}
        selected=[sorted(g,key=lambda q:float(q["process_s"]))[len(g)//2] for g in by_scene.values()]
        t={k:sum(float(q[k]) for q in selected) for k in
           ("process_s","track_s","overlap_s","map_s","worker_s","cpu_s")}
        t["device_mib"]=max(float(q["peak_mib"]) for q in subset)
        t["rss_mb"]=max(int(q["rss_bytes"]) for q in subset)/1.e6
        t["sharing"]=sum(int(q["concurrent"]) for q in subset)
        if a in PROGRAMS:
            for k in ("base_s","init_s","warm_s","wait_s","proposal_s","load_s","save_s","move_s",
                      "factor_s","schur_s","inference_s","ray_s","optical_s"):
                t[k]=sum(float(meta[key(v)][k]) for v in selected)
            t["allocation_mb"]=max(int(meta[key(q)]["peak_allocated"]) for q in subset)/1.e6
            t["max_pose"]=max(float(moves[key(q)]["max_pose"]) for q in subset)
            t["max_mean_center_um"]=max(float(moves[key(q)]["mean_center_um"]) for q in subset)
            t["action_equal"]=sum(int(moves[key(q)]["action_equal"]) for q in subset)
            t["max_fraction"]=max(int(meta[key(q)]["links"])/(384*int(q["writes"])**2) for q in subset)
        summaries[a]=t
    if pilot:
        return dict(processes=len(times),checks=numeric(p.parent),timing=summaries)
    with patch.multiple(earlier,ROOT=p,ARMS=("go",*[a for a in ORDER if a!="go"])):
        result=earlier.check("raw")
    fastest=sum(median(max(float(x["track_s"]),float(x["worker_s"])) for x in times
                       if x["scene"]==scene and x["arm"]=="go") for scene in earlier.SCENES)
    for a,row in summaries.items():
        row["ratio_hide_external_tracker"]=fastest/row["process_s"]
    return dict(**result,checks=numeric(p.parent),timing=summaries)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(ROOT/sys.argv[1]),allow_nan=False,indent=2))
