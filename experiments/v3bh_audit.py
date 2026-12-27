"""Check raw-stage scheduling, quality and resource accounting with only public receipts."""
from pathlib import Path
from statistics import median
from unittest.mock import patch
import json
import csv
import sys
from experiments import v3ag_audit as audit

HOME=Path(__file__).resolve().parents[1]/"results/v3bh"
PROGRAMS=("old","serial","overlap","paged","paged_only","fine","substitute")
ALIASES=("go",*PROGRAMS,"compact")
PIPE=("overlap","paged","fine","substitute")
PAGED=("paged","paged_only","fine","substitute")


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def inspect(folder,pilot=False):
    prefix="" if pilot else "raw_"
    times=read(folder/(prefix+"times.csv"))
    extra=read(folder/(prefix+"details.csv"))
    id_of=lambda q:(q["scene"],q["arm"],q["rep"])
    details={id_of(r):r for r in extra}
    assert len(times)==(14 if pilot else 108)
    assert len(details)==len(extra)==(14 if pilot else 84)
    clock={id_of(r):r for r in times}
    assert len(clock)==len(times)
    assert len({q["mapper"] for q in times if q["arm"] in PROGRAMS and q["arm"]!="old"})==1
    assert len({q["tracker"] for q in times})==1
    assert len({q["model"] for q in extra})==1
    for q in times:
        assert q["mode"]=="raw"
        elapsed,front,work,tail,both=[float(q[k]) for k in
                ("process_s","track_s","worker_s","map_s","overlap_s")]
        assert 0.<=both<min(work,front) and elapsed>=work+front-both-1.e-7
        assert abs(work-both-tail)<1.e-7
        a=q["arm"]
        if a not in PROGRAMS:
            assert a in ("compact","go") and both==0.
            continue
        h=details[id_of(q)]
        assert (both>0.)==(a in PIPE)==(h["deferred"]=="1")
        assert (h["paged"]=="1")== (a in PAGED)
        assert h["profile"]==("replace" if a=="substitute" else "full")
        assert h["stride"]==("3" if a=="fine" else "4")
        assert h["parameters"]=="42653202" and h["messages"]=="66" and h["seed"]=="11"
        assert all(q[k]==h[k] for k in ("sensor","camera","map_id","writes","points","output_bytes"))
        assert int(q["output_bytes"])==int(q["points"])*16+72
        assert float(h["wait_s"])>=0. and float(h["prepared_s"])<=work
        if not a in PIPE:
            assert float(h["wait_s"])==0.
        assert int(h["peak_allocated"])>0 and int(h["active"])<=int(h["born"])
    groups=sorted({(t["scene"],t["rep"]) for t in times})
    diagnostics=[]
    for s,t in groups:
        items=[details[s,a,t] for a in PROGRAMS if a!="fine"]
        reference=details[s,"old",t]
        assert all(q["model"]==reference["model"] for q in items)
        diagnostics.append(dict(scene=s,rep=t,owners=len({q["owner"] for q in items}),
                proposals=len({q["source"] for q in items}),unique_actions=len({q["action"] for q in items}),
                min_activated=min(int(q["active"]) for q in items),
                max_activated=max(int(q["active"]) for q in items)))
    if pilot:
        compare=read(folder/"compared.csv")
        assert len(compare)==12
        return dict(processes=len(times),groups=diagnostics,
                    max_activation=max(int(q["active_change"]) for q in compare),
                    max_pose=max(float(q["max_pose"]) for q in compare),
                    max_mean_center_um=max(float(q["mean_center_um"]) for q in compare))
    with patch.multiple(audit,ROOT=folder,ARMS=ALIASES):
        answers=audit.check("raw")
    totals={}
    for a in ALIASES:
        runs=[q for q in times if q["arm"]==a]
        group={s:[q for q in runs if q["scene"]==s] for s in audit.SCENES}
        chosen=[sorted(rows,key=lambda q:float(q["process_s"]))[1] for rows in group.values()]
        totals[a]={k:sum(float(x[k]) for x in chosen) for k in (
              "process_s","track_s","worker_s","overlap_s","map_s","cpu_s")}
        totals[a]["peak_mib"]=max(float(q["peak_mib"]) for q in runs)
        totals[a]["rss_mb"]=max(float(q["rss_bytes"]) for q in runs)/1.e6
        totals[a]["peer_runs"]=sum(int(q["concurrent"]) for q in runs)
        if a in PROGRAMS:
            total=totals[a]
            for k in ("init_s","wait_s","load_s","proposal_s","factor_s","schur_s","inference_s",
                      "optical_s","save_s","move_s","base_s"):
                total[k]=sum(float(details[id_of(q)][k]) for q in chosen)
    # Sensitivity only: assume the external program could perfectly hide tracking.
    lower=sum(median(max(float(q["track_s"]),float(q["worker_s"])) for q in times
                     if q["arm"]=="go" and q["scene"]==s) for s in audit.SCENES)
    for a in totals:
        totals[a]["if_external_track_hidden"]=lower/totals[a]["process_s"]
    return dict(**answers,phase_totals=totals,groups=diagnostics)


if __name__=="__main__":
    assert __debug__
    location=Path(sys.argv[1]) if len(sys.argv)>1 else HOME/"paired"
    print(json.dumps(inspect(location,location.name=="probe"),indent=2,allow_nan=False))
