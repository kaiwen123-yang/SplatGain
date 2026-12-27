"""Recompute the real activation, proxy-label, slot and camera ablations from tracked numbers."""
from pathlib import Path
import csv
import json
from hashlib import sha256
from math import isclose

ROOT=Path(__file__).resolve().parents[1]/"results"


def read(name):
    with (ROOT/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def close(a,b):
    assert isclose(float(a),float(b),abs_tol=1.e-7,rel_tol=1.e-11),(a,b)


def right(row):
    return round(int(row["valid"])*float(row["ok10_pct"])/100.)


def audit():
    activation=read("v3bf/edits")
    subset=read("v3bf/scores")
    base={(x["system"],x["arm"]):x for x in subset}
    assert len(base)==len(subset)==18 and len(activation)==144
    untouched=read("v3bf/unchanged")
    assert len({(x["mode"],x["scene"],x["system"]) for x in untouched})==len(untouched)==14
    for x in untouched:
        assert int(x["net"])==0
        local=[q for q in activation if all(q[t]==x[t] for t in ("mode","scene","system"))]
        assert len(local)==9 and all(int(q["changed"])==0 and q["field"]==x["field"] for q in local)
    for x in subset:
        q,=[e for e in activation if all(e[k]==x[k] for k in ("mode","scene","system","arm"))]
        assert x["field"]==q["field"] and x["views"]=="33"
        old=base[x["system"],"prior"]
        assert int(x["net"])==int(x["gained"])-int(x["harmed"])==right(x)-right(old)
    locations=read("v3bf/local")
    aggregate=read("v3bf/support")
    beams=read("v3bf/rays")
    assert (len(locations),len(aggregate),len(beams))==(27,12,248)
    for item in aggregate:
        group=[r for r in beams if all(r[k]==item[k] for k in ("system","group","kind"))]
        assert len(group)==int(item["views"])
        assert max(group,key=lambda r:int(r["center_planned"]))["index"]==item["example"]
        for k in list(item)[5:]:
            assert sum(int(x[k]) for x in group)==int(item[k])
        for a in ("center_","side_"):
            assert sum(int(item[a+k]) for k in ("support","clear","front"))==int(item[a+"valid"])<=int(item[a+"planned"])
    for r in locations:
        assert int(r["ok10"])-int(r["first"])==int(r["gained"])-int(r["harmed"])
    initial={r["system"]:r for r in read("v3bj/identity")}
    tracks={r["clock"]:r for r in read("v3bj/tracks")}
    assert len(initial)==2 and len(tracks)==7
    fields=read("v3bj/maps")
    scores=read("v3bj/scores")
    regional=read("v3bj/local")
    shifts=read("v3bj/edits")
    rays=read("v3bj/projection")
    assert (len(fields),len(scores),len(regional),len(shifts),len(rays))==(112,112,168,21,21)
    index={(r["system"],r["clock"],r["arm"]):r for r in scores}
    assert len(index)==112 and len({v["valid"] for v in scores})==1
    for r in regional:
        assert int(r["hit"])-int(r["old"])==int(r["gained"])-int(r["harmed"])
    for v in fields:
        a,t,k=v["system"],v["clock"],v["arm"]
        assert v["track"]==tracks[t]["track"] and v["writes"]==tracks[t]["writes"]=="169"
        assert v["source"]==initial[a]["source"] and int(v["reference"])==int(t=="reference")
        assert int(v["points"])==int(initial[a]["points"])+sum(int(r["replacements"]) for r in shifts
                  if r["system"]==a and r["clock"]==t)
        x=index[a,t,k]
        assert x["field"]==v["field"] and x["views"]=="33"
        assert index[a,t,x["source"]]["table"]==x["table"]
        assert int(x["net"])==int(x["gained"])-int(x["harmed"])==right(x)-right(index[a,t,"prior"])
        if t=="raw" and k in ("prior","physical","clear","add"):
            b={"physical":"extra","clear":"clear_only"}.get(k,k)
            assert abs(right(x)-right(base[a,b]))<80
    for r in rays:
        for prefix in ("center_","side_"):
            assert int(r[prefix+"valid"])==sum(int(r[prefix+t]) for t in ("support","clear","front"))
    contrasts=[]
    for a in initial:
        for t in tracks:
            def val(k,clock=t):
                return right(index[a,clock,k])
            # The isolated patch is on the original map. Compare it to the original baseline.
            alone=val("isolated")-val("prior","raw")
            all_together=val("physical")-val("prior")
            camera=val("prior")-val("prior","raw")
            interaction=all_together-alone
            assert camera+alone+interaction==val("physical")-val("prior","raw")
            contrasts.append(dict(system=a,clock=t,source_motion=camera,
                patch_on_original=alone,patch_on_corrected=all_together,interaction=interaction,
                moved_minus_detached=val("physical")-val("detached"),
                physical_minus_weak=val("physical")-val("weak"),
                physical_minus_clear=val("physical")-val("clear")))
    return dict(activation=len(activation),unchanged=len(untouched),projection_rows=len(beams),
        trajectories=len(tracks),fields=len(index),reads=sum(int(r["views"]) for r in scores if r["arm"]==r["source"]),
        figure=sha256((ROOT/"v3bj/room.png").read_bytes()).hexdigest(),comparisons=contrasts)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),indent=2,allow_nan=False))
