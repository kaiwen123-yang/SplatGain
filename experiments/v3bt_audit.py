"""Recompute wall-clock, resource, training and map identities without GPU dependencies."""
import csv
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch
from itertools import product
import sys
from experiments import v3ag_audit as audit
from experiments.v3bt_plan import CONFIG,REGIMES,ORDER,THREADS

ROOT=Path(__file__).resolve().parents[1]/"results/v3bt"


def read(path):
    with path.open("r",encoding="utf8") as f:
        return list(csv.DictReader(f))


def record(row):
    return row["scene"],row["rep"],row["arm"]


def audit_chain(work):
    regime=work.name
    assert regime in REGIMES
    models=read(work/"raw_details.csv")
    times=read(work/"raw_times.csv")
    front=read(work/"raw_front.csv")
    scores=read(work/"raw_scores.csv")
    register=read(work.parents[1]/("v3bs" if regime=="symmetric" else "v3bn")/"tracks.csv")
    weights=read(work.parents[1]/"v3aw/au_weights_11.csv")
    expected={q["scene"]:q for q in register if q["mode"]==regime}
    w={q["kind"]:q for q in weights}
    rec={record(q):q for q in times}
    inputs={record(q):q for q in front}
    details={record(q):q for q in models}
    assert len(rec)==len(times)==len(inputs)==len(front)==len(scores)==len(ORDER)*12
    assert len(models)==len(details)==len(CONFIG)*12
    assert len({q["mapper"] for q in times if q["arm"] in CONFIG})==1
    assert len({q["tracker"] for q in times})==1
    for k,r in rec.items():
        s,j,a=k
        source=inputs[k]
        ref=expected[s]
        assert all(r[t]==ref[t] for t in ("track","camera","sensor","writes","tracker"))
        assert source["registration"]==ref["registration"] and source["tracker"]==r["tracker"]
        assert source["refit"]=="direct" and int(source["threads"])==THREADS
        assert source.get("alignment","off")==("off" if regime=="direct" else "symmetric")
        assert all(source[t]==ref[t] for t in ("connected","tested","sampled","scheduled","located","long_edges","steps"))
        F,W,O,B=[float(r[t]) for t in ("track_s","process_s","overlap_s","worker_s")]
        assert 0<=O<min(F,B) and W+1.e-7>=F+B-O and abs(B-O-float(r["map_s"]))<1.e-7
        assert float(source["prepared_s"])<=F
        assert (O>0)==(a in CONFIG)
        if a in CONFIG:
            q=details[k]
            kind={"plain":"plain","pool":"pool"}.get(a,"joint")
            assert r["params"]==q["model"]==w[kind]["export"] and q["weights"]==w[kind]["parameters_sha"]
            assert q["parameters"]=="42653202" and q["messages"]=="66"
            assert q["seed"]=="11" and q["policy"]==("mute" if a=="mute" else "learned")
            assert q["profile"]==CONFIG[a][3] and q["packed"]==q["paged"]==q["deferred"]=="1"
            assert (float(q["warm_s"])>0.)==(a!="packed")
            assert all(q[t]==r[t] for t in ("map_id","points","sensor","camera","output_bytes","writes"))
            assert float(q["prepared_s"])<=B and int(r["output_bytes"])==72+16*int(r["points"])
    for s in audit.SCENES:
        for j in ("0","1","2"):
            block=[details[s,j,a] for a in CONFIG]
            for key in ("owner","old","source","points","writes","ray_hits","output_bytes"):
                assert len({q[key] for q in block})==1
    with patch.multiple(audit,ROOT=work,ARMS=("go",*[a for a in ORDER if a!="go"])):
        proof=audit.check("raw")
    # Descriptive resampling of these four fixed development sequences.
    # Enumerate every ordered sample, rather than infer new independent scenes.
    def times_for(a):
        return {s:median(float(rec[s,j,a]["process_s"]) for j in ("0","1","2")) for s in audit.SCENES}
    by_scene={a:times_for(a) for a in ORDER}
    ref=by_scene["go"]
    limit=sum(median(max(float(x["track_s"]),float(x["worker_s"])) for x in times
                  if x["arm"]=="go" and x["scene"]==s) for s in audit.SCENES)
    resource={}
    for a in ORDER:
        duration=by_scene[a]
        subset=[q for q in times if q["arm"]==a]
        selected=[sorted((q for q in subset if q["scene"]==s),key=lambda x:float(x["process_s"]))[1]
                for s in audit.SCENES]
        rate=[sum(ref[s] for s in take)/sum(duration[s] for s in take)
              for take in product(audit.SCENES,repeat=4)]
        peers=[int(q["concurrent"]) for q in subset]
        moves={k:sum(float(q[k]) for q in selected) for k in
               ("process_s","track_s","worker_s","overlap_s","map_s","cpu_s")}
        moves.update(peak_mib=max(float(q["peak_mib"]) for q in subset),
             rss_mb=max(int(q["rss_bytes"]) for q in subset)*1.e-6,shared=sum(peers),
             ratio_if_external_overlaps=limit/sum(duration.values()),
             ratio_samples_ge_10=sum(v>=10. for v in rate),resamples=len(rate),
             by_scene={s:ref[s]/duration[s] for s in ref})
        for k in ("read_features_s","links_s","alignment_s","optimize_s"):
            moves[k]=sum(float(inputs[record(q)].get(k,0.)) for q in selected)
        resource[a]=moves
    return dict(**proof,resources=resource)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit_chain(ROOT/sys.argv[1]),indent=2,allow_nan=False))
