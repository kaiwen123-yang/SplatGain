"""Rebuild AX capacity checks and BC optics contrasts without the mapper or rendering backend."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import csv
import json
import math
import sys

KEYS=("ok10_pct","ok2_pct","edge10_pct","close_pct","distant_pct","miss_pct","mae_cm",
      "r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct","psnr","ssim","lpips")
MIN={"mae_cm","close_pct","distant_pct","miss_pct","lpips","r3_side_false_pct"}
HOME=Path(__file__).resolve().parents[1]/"results"


def read(file):
    with file.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def eq(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1.e-8,rel_tol=1.e-10),(x,y)


def audit(root):
    ax=root.name=="v3ax"
    assert ax or root.name=="v3bc"
    target,conditions=(360,{"known","sensor","anchored","learned"}) if ax else (300,{"raw","fixed","anchored","learned"})
    fields,scores,results=[read(root/(k+".csv")) for k in ("maps","scores","summary")]
    refs=read(root/"controls.csv") if ax else []
    fields_by={(r["condition"],r["scene"],r["arm"]):r for r in fields}
    scores_by={(r["condition"],r["scene"],r["arm"]):r for r in scores+refs}
    assert len(fields_by)==len(fields)==len(scores)==target
    assert len(scores_by)==target+(48 if ax else 0)
    group=defaultdict(list)
    for q in scores+refs:
        condition,s,arm=q["condition"],q["scene"],q["arm"]
        group[condition,s].append(q)
        eq(sum(float(q[k]) for k in ("close_pct","distant_pct","miss_pct","ok10_pct")),100.)
        if arm not in ("go","before"):
            r=fields_by[condition,s,arm]
            assert r.items()<=q.items()
            assert int(q["bytes"])==int(q["points"])*16+72
            prior=scores_by[condition,s,q["source"]]
            assert q["table"]==prior["table"] and q["map_id"]==prior["map_id"]
            if ax:
                assert int(q["bytes"])<=int(q["budget"])
            elif arm=="base":
                assert q["map_id"]==q["parent"]
            else:
                if arm in ("colour","frozen_width"):
                    assert q["widths"]=="0"
                if arm in ("colour","frozen_peak"):
                    assert q["peaks"]=="0"
    assert {k for k,s in group}==conditions and len(group)==target//15
    for (k,s),rows in group.items():
        assert len(rows)==(17 if ax else 15)
        common=["views","valid","sensor","track"]
        common+=(["budget","constrained"] if ax else ["points","poses","bytes","parent"])
        assert all(len({r[v] for r in rows})==1 for v in common)
        if ax:
            ref=scores_by[k,s,"go"]
            assert ref["bytes"]==ref["budget"]
        for a in rows:
            if a["arm"].endswith("_flat") or a["arm"]=="colour":
                prior=scores_by[k,s,"base" if a["arm"]=="colour" else a["arm"][:-5]]
                for name in ("ok10_pct","ok2_pct","mae_cm","miss_pct","close_pct","edge10_pct"):
                    eq(a[name],prior[name])
    checked=0
    for summary in results:
        subset=[r for r in scores+refs if r["condition"]==summary["condition"] and r["arm"]==summary["arm"]
               and (summary.get("scope","all")=="all" or r["constrained"]=="1")]
        assert int(summary["scenes"])==len(subset)>0
        assert int(summary["views"])==sum(int(r["views"]) for r in subset)
        if ax:
            assert int(summary["bytes"])==sum(int(r["bytes"]) for r in subset)
            assert int(summary["cap"])==sum(int(r["budget"]) for r in subset)
        for name in KEYS:
            values=[float(r[name]) for r in subset if r[name]]
            assert len(values)==int(summary[name+"_n"])
            if values:
                eq(summary[name],mean(values))
                checked+=1
            else:
                assert summary[name]==""
    if ax:
        paired=read(root/"paired.csv")
        for row in paired:
            k=row["condition"]
            candidates=[(scores_by[k,s,row["arm"]],scores_by[k,s,row["control"]])
                     for t,s in group if t==k and (row["scope"]=="all" or scores_by[k,s,"go"]["constrained"]=="1")]
            key=row["metric"]
            differences={a["scene"]:float(a[key])-float(b[key]) for a,b in candidates if a[key] and b[key]}
            assert len(differences)==int(row["scenes"])
            for name,v in differences.items():
                eq(v,row[name])
            eq(mean(differences.values()),row["average"])
            sign=-1 if key in MIN else 1
            assert sum(t*sign>0 for t in differences.values())==int(row["wins"])
            checked+=len(differences)+2
    controls=(("aware","even"),("aware","single"),("wide_aware_flat","before"),("wide_aware_flat","go"),
              ("wide_aware","wide_cover"),("wide_aware_stop","go")) if ax else (
              ("ordered","base"),("ordered","previous"),("ordered","drop_margin"),("moment","base"),
              ("ordered","drop_curve"),("ordered","frozen_width"),("ordered","frozen_peak"))
    contrasts={}
    for key in sorted(conditions):
        out={}
        names=sorted(s for k,s in group if k==key)
        for a,b in controls:
            record={}
            for name in KEYS:
                use={s:float(scores_by[key,s,a][name])-float(scores_by[key,s,b][name]) for s in names
                     if scores_by[key,s,a][name] and scores_by[key,s,b][name]}
                if not use:
                    continue
                sign=-1 if name in MIN else 1
                record[name]=dict(raw=mean(use.values()),wins=sum(t*sign>0. for t in use.values()),
                          pairs=len(use),worst_omission=min(mean(sign*y for k,y in use.items() if k!=s)
                          for s in use) if len(use)>1 else None)
            out[a+"_vs_"+b]=record
        contrasts[key]=out
    actual=[q for q in scores if q["source"]==q["arm"]]
    return dict(paths=len(scores),render_calls=len(actual),logical_views=sum(int(a["views"]) for a in scores),
                rendered_views=sum(int(a["views"]) for a in actual),verified_cells=checked,comparisons=contrasts)


if __name__=="__main__":
    assert __debug__
    folder=HOME/sys.argv[1]
    print(json.dumps(audit(folder),indent=2,allow_nan=False))
