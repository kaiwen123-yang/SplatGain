"""Recompute the whole endpoint contrast in counts and percent, from public data only."""
from pathlib import Path
import csv
import json
from statistics import mean
import sys

ORDER = ("camera","old","new")


def audit(root):
    def load(name):
        with (root/(name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    rows = load("credit")
    counts = load("cells")
    changes = load("changes")
    views = load("views")
    assert (len(rows),len(counts),len(changes),len(views))==(360,576,504,243)
    def context(r):
        return r["scene"],r["seed"],r["area"]
    cells = {(*context(r),int(r["bits"])):r for r in counts}
    assert len(cells)==len(counts)
    for q in rows:
        vals = [int(cells[context(q)+(k,)][q["field"]]) for k in range(8)]
        # Weights for an empty, one-member or two-member predecessor coalition.
        for j,name in enumerate(ORDER):
            part = sum((vals[k | (1<<j)]-vals[k])*(1 if k.bit_count()==1 else 2)
                       for k in range(8) if not k&(1<<j))
            assert abs(part-6.*float(q[name]))<1.e-7
        assert int(float(q["delta"]))==vals[7]-vals[0]
        assert abs(sum(float(q[n]) for n in ORDER)-float(q["delta"]))<1.e-7
    result = {}
    for area in ("all","edge","r3","r7","r3_side","r7_side"):
        by_metric = {}
        for field in ("good","close","far","missing","good2"):
            group = [q for q in rows if q["area"]==area and q["field"]==field]
            assert len(group)==12
            report = lambda subset: {k:sum(float(q[k]) for q in subset)/3
                                     for k in ("delta",*ORDER,"camera_old","camera_new","old_new","triple")}
            groups = {s:report([q for q in group if q["scene"]==s]) for s in sorted({q["scene"] for q in group})}
            pct = {k:mean(float(q[k])/int(q["valid"])*100 for q in group) for k in ("delta",*ORDER)}
            by_metric[field] = dict(mean_count=report(group),per_scene=groups,macro_pp=pct)
        result[area]=by_metric
    comparison = {}
    for arm in sorted({r["control"] for r in changes}):
        t = [q for q in changes if q["area"]=="all" and q["control"]==arm]
        assert len(t)==12
        to = lambda k:sum(int(q[k]) for q in t)
        g = {a:to(a+"_good") for a in ("close","far","missing")}
        h = {a:to("good_"+a) for a in g}
        net = sum(g.values())-sum(h.values())
        comparison[arm]=dict(gained=g,harmed=h,net=net)
        if arm=="blank":
            assert abs(net-3*result["all"]["good"]["mean_count"]["delta"])<1.e-7
            for key in [k for k in t[0] if "_" in k]:
                assert to(key)==sum(int(q[key]) for q in views)
    return dict(splits=result,exchange=comparison)


if __name__=="__main__":
    assert __debug__
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"results/v3at"
    print(json.dumps(audit(folder),indent=2,allow_nan=False))
