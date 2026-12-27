"""Check pose-response contrasts and the sensor-only chooser from published scalar records."""
from pathlib import Path
from statistics import mean
from collections import Counter
import csv
import json
import math
import sys

METRICS=("ok10_pct","ok2_pct","edge10_pct","close_pct","miss_pct","r3_ok10_pct","r3_side_false_pct","r7_three_shape_pct")
LEVELS=("t000","t025","t050","t075","t100")


def audit(folder):
    def read(key):
        with (folder/(key+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    def check(x,y):
        assert math.isclose(float(x),float(y),rel_tol=1.e-10,abs_tol=1.e-10),(x,y)
    sensors=read("witness_inputs")
    assert sum(int(t["available"]) for t in sensors)==79 and sum(int(t["planned"]) for t in sensors)==83
    streams={(t["scene"],s) for t in sensors for s in ("11","29","47")}
    def key(t):
        return (t["scene"],t["seed"]),t["choice"],t["transform"]
    scores,old,witness,chosen,terms,summary=[read(k) for k in ("scores","maps","witness","selected","parts","summary")]
    assert [len(k) for k in (scores,old,witness,chosen,terms,summary)]==[168,168,120,12,96,15]
    assert sum(int(r["views"]) for r in scores)==3402
    rows={key(t):t for t in scores}
    assert len(rows)==168 and all(rows[key(t)].items()>=t.items() for t in old)
    for r in scores:
        check(100.*int(r["ok10"])/int(r["valid"]),r["ok10_pct"])
    select=Counter()
    gain=[]
    losses=[]
    by={k:[] for k in METRICS}
    for v in sorted(streams):
        local=[r for r in witness if key(r)[0]==v]
        assert len(local)==10 and len({r["valid"] for r in local})==1
        assert all(rows[key(t)]["map_id"]==t["map_id"] for t in local)
        best=min(local,key=lambda r:(-int(r["ok10"]),float(r["clipped"]),r["transform"],r["choice"]))
        pick,=[t for t in chosen if key(t)[0]==v]
        assert best.items()<=pick.items() and rows[key(pick)]["selected"]=="1"
        select["/".join(key(pick)[1:])]+=1
        def value(a,t,k="ok10_pct"):
            return float(rows[v,a,t][k])
        gain.append(float(rows[key(pick)]["ok10_pct"])-value("outside","t000"))
        for a in ("joint","outside"):
            levels=[value(a,x) for x in LEVELS]
            losses.append([q-p for p,q in zip(levels[:-1],levels[1:])])
            unit=value(a,"t100","quadratic_improvement")
            for t in LEVELS:
                tau=int(t[1:])/100.
                check(unit*tau*(2.-tau),value(a,t,"quadratic_improvement"))
        for k in METRICS:
            x=value("outside","t000",k)
            left=value("outside","t100",k)
            right=value("joint","t000",k)
            y=value("joint","t100",k)
            f,=[r for r in terms if (r["scene"],r["seed"])==v and r["metric"]==k]
            check(y-x,f["delta"])
            check(left-x-right+y,2.*float(f["response"]))
            check(y-x-float(f["response"]),f["choice"])
            check(y-left-(right-x),f["interaction"])
            check(y-value("joint","stored",k),f["joint_replay"])
            check(x-value("outside","stored",k),f["outside_replay"])
            by[k].append(f)
    assert sum(int(q["selected"]) for q in scores)==12
    for r in summary:
        group=[q for q in scores if (q["selected"]=="1" if r["choice"]=="witness"
                  else key(q)[1:]==(r["choice"],r["transform"]))]
        assert len(group)==12
        for k in METRICS:
            check(mean(float(q[k]) for q in group),r[k])
    return dict(paths=len(rows),selected=dict(select),query_delta_vs_sequential=mean(gain),
                witness_wins=sum(x>0. for x in gain),witness_losses=sum(x<0. for x in gain),
                step_declines=sum(x<0. for r in losses for x in r),
                curves_with_all_declines=sum(max(v)<0. for v in losses),
                summary={k:{name:mean(float(q[name]) for q in v) for name in
                           ("delta","choice","response","interaction")} for k,v in by.items()},
                positive_response={k:sum(float(q["response"])>0. for q in v) for k,v in by.items()})


if __name__=="__main__":
    assert __debug__
    p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"results/v3az"
    print(json.dumps(audit(p),indent=2,allow_nan=False))
