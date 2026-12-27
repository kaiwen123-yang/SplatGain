"""Fold-free, standard-library recheck of the original synthetic geometry and active slots."""
from pathlib import Path
from statistics import mean
import sys
import csv
import json
import math

WIDTHS=(12,23,42)


def audit(path):
    def read(name):
        with (path/(name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    def equal(a,b):
        assert math.isclose(float(a),float(b),abs_tol=1.e-9,rel_tol=1.e-10),(a,b)
    def key(r):
        return r["mode"],r["test"],r["arm"]
    def sim(r):
        return r["test"].split("_")[0] in ("move","birth","clear","still")
    def match(a,b):
        return (a["mode"]==b["mode"] and a["arm"]==b["arm"] and int(a["shift_mm"])==30*int(b["test"][-1]))
    edits=read("edits")
    samples=read("simulation")
    by={key(r):r for r in edits}
    assert len(by)==len(edits)==504 and len(samples)==144
    assert {key(r) for r in samples}=={key(r) for r in edits if sim(r)}
    assert all(int(q["changed"])==0 for q in edits if not sim(q))
    for q in edits:
        baseline=by[q["mode"],q["test"],"prior"]
        assert all(q[k]==baseline[k] for k in ("points","float_bytes","slots","parent"))
        assert int(q["float_bytes"])==int(q["points"])*56
        if q["arm"]!="erase":
            assert q["active"]==baseline["active"]
        else:
            assert int(q["active"])+int(q["slots"])==int(baseline["active"])
    for q in samples:
        assert q["field"]==by[key(q)]["field"]
        assert int(q["views"])==8
        equal(sum(float(q[k]) for k in ("ok10_pct","close_pct","distant_pct","miss_pct")),100.)
    totals=read("totals")
    assert len(totals)==36
    for r in totals:
        group=[q for q in samples if match(r,q)]
        assert len(group)==4
        for k in ("views","valid","hits","introduced_n","vacated_n","thin_n","background_n"):
            equal(sum(int(q[k]) for q in group),r[k])
        for k in ("ok10_pct","ok2_pct","close_pct","miss_pct","distant_pct","thin_ok_pct","vacated_ok_pct",
                  "introduced_ok_pct","background_ok_pct","ghost_pct"):
            den="vacated_n" if k=="ghost_pct" else k.split("_")[0]+"_n" if k.startswith(
                     ("thin_","background_","introduced_","vacated_")) else "valid"
            equal(sum(round(float(x[k])*int(x[den])/100.) for x in group if x[k])*100./int(r[den]),r[k])
        for k in ("ssim","lpips"):
            equal(mean(float(x[k]) for x in group),r[k])
    records=read("dimensions")
    summary=read("cross_sections")
    assert len(records)==432 and len(summary)==108
    for q in records:
        assert int(q["lines"])==648
        equal(120.,sum(float(q[k]) for k in ("true_raster_mm","near_side_mm","far_side_mm","miss_side_mm","correct_side_mm")))
        assert 0.<=float(q["three_pct"])<=min(float(q["axis_pct"]),float(q["both_sides_pct"]))
    for r in summary:
        group=[q for q in records if match(r,q) and q["width_mm"]==r["width_mm"]]
        assert len(group)==4 and int(r["lines"])==4*648
        for k in list(r)[4:]:
            if k!="lines":
                equal(mean(float(x[k]) for x in group),r[k])
    markers=read("estimates")
    assert len(markers)==36
    for q in markers:
        assert float(q["core"])>=.97 and float(q["side"])<=.025 and int(q["views"])>=5
    checks={}
    for r in summary:
        if r["mode"]=="checked" and r["shift_mm"]=="30":
            checks.setdefault(r["arm"],{})[r["width_mm"]]=dict(
                 lines=int(r["lines"]),three=round(float(r["three_pct"])*int(r["lines"])/100.),
                 false_mm=float(r["near_side_mm"]),in_band_mm=float(r["depth_matched_mm"]))
    return dict(deliveries=len(edits),unchanged_real=sum(not sim(q) for q in edits),
                observations=sum(int(r["views"]) for r in samples if r["source"]==r["arm"]),
                windows=len(records),schemes=len(totals),checked=checks)


if __name__=="__main__":
    assert __debug__
    p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"results/v3be"
    print(json.dumps(audit(p),indent=2,allow_nan=False))
