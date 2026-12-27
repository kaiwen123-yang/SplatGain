"""Recheck only public aggregates from the three laps. Never reads sensor or pose files."""
from pathlib import Path
import csv
import json
import math
import sys

ARMS=("none","direction","clipped","peak","core","round","small","wide")
TOTALS=("absent","views","valid","hits","gained","harmed","net","repaired_front","lost_front",
        "newly_missing","newly_seen","new_front","r3_count","r7_count","r3_flank_count","r7_flank_count")
RATES={"valid":("ok2_pct","ok10_pct","miss_pct","close_pct","distant_pct"),
       "r3_count":("r3_ok10_pct","r3_three_shape_pct"),
       "r7_count":("r7_ok10_pct","r7_three_shape_pct"),
       "r3_flank_count":("r3_side_false_pct",),"r7_flank_count":("r7_side_false_pct",)}


def num(r,den,key):
    value=int(r[den])*float(r[key])/100.
    assert abs(value-round(value))<1.e-5,(den,key,value)
    return round(value)


def audit(root):
    def read(name):
        with (root/(name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    scopes=read("folds")
    totals=read("corridor")
    records=read("actions")
    assert len(scopes)==len(records)==24 and len(totals)==8
    assert {r["arm"] for r in totals}==set(ARMS)
    baseline,=[q for q in totals if q["arm"]=="none"]
    fields={}
    for i in ("1","2","3"):
        group=[q for q in records if q["fold"]==i]
        assert len(group)==8 and {r["arm"] for r in group}==set(ARMS)
        assert all(len({r[k] for r in group})==1 for k in ("points","bytes"))
        fields[i]=int(group[0]["points"])
    checks=0
    result={}
    for q in totals:
        name=q["arm"]
        rows=[r for r in scopes if r["arm"]==name]
        assert [r["fold"] for r in rows]==["1","2","3"]
        assert (q["absent"],q["views"],q["valid"])==("6","1158","182225898")
        for k in TOTALS:
            assert sum(int(r[k]) for r in rows)==int(q[k])
            checks+=1
        for d,keys in RATES.items():
            for k in keys:
                assert sum(num(r,d,k) for r in rows)==num(q,d,k)
                checks+=1
        for k in ("lpips","ssim"):
            got=sum(float(r[k])*int(r["views"]) for r in rows)/int(q["views"])
            assert math.isclose(float(q[k]),got,rel_tol=1.e-9)
            checks+=1
        for r in [q,*rows]:
            ref=baseline if "fold" not in r else next(t for t in scopes if t["arm"]=="none" and t["fold"]==r["fold"])
            assert int(r["net"])==int(r["gained"])-int(r["harmed"])
            assert int(r["net"])==num(r,"valid","ok10_pct")-num(ref,"valid","ok10_pct")
            assert sum(num(r,"valid",k) for k in ("ok10_pct","miss_pct","close_pct","distant_pct"))==int(r["valid"])
            assert (num(r,"valid","miss_pct")-num(ref,"valid","miss_pct")
                    ==int(r["newly_missing"])-int(r["newly_seen"]))
        deltas={k:num(q,d,k)-num(baseline,d,k) for d,keys in RATES.items() for k in keys}
        count=lambda k,positive:sum(positive*(float(r[k])-float(
            next(x for x in scopes if x["arm"]=="none" and x["fold"]==r["fold"])[k]))>0 for r in rows)
        conditions=("ok10_pct","r3_ok10_pct","r7_ok10_pct","r3_three_shape_pct",
                    "r7_three_shape_pct","miss_pct","r3_side_false_pct","r7_side_false_pct")
        direction={k:(-1 if k in ("miss_pct","r3_side_false_pct","r7_side_false_pct") else 1) for k in conditions}
        passed=all(deltas[k]*sign>=0 for k,sign in direction.items()) and all(
            deltas[k]<0 for k in ("r3_side_false_pct","r7_side_false_pct"))
        result[name]=dict(pixel_changes=deltas,wins={k:count(k,sign) for k,sign in direction.items()},passed=passed)
    return dict(fold_sizes=fields,measurements=int(baseline["valid"]),checks=checks,arms=result)


if __name__=="__main__":
    assert __debug__
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"results/v3as"
    print(json.dumps(audit(root),indent=2))
