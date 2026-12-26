"""Outcome-only diagnostic. Hindsight choice among whole-frame actions, with histories held fixed."""
from collections import defaultdict
from pathlib import Path
import csv
from statistics import mean

from experiments.v3h_stream_report import publish

PUB = Path(__file__).resolve().parents[1]/"results/v3aa"
ALL = ("signed","plain","pool","external","fixed","blank","shift","inverse","blind","sequential","sensor","direct")
FAMILIES = {"bias":("signed","blank","shift","inverse"),"learned":ALL[:5],
            "switch":("signed","sensor","direct","sequential"),"any":ALL}


def detail(rows):
    q = defaultdict(dict)
    for r in rows:
        key = r["scene"],r["seed"],int(r["index"])
        if r["arm"] in q[key]:
            raise ValueError("duplicate intervention")
        q[key][r["arm"]] = r
    out = []
    for (s,k,i),group in sorted(q.items()):
        if set(group)!=set(ALL):
            raise ValueError("missing intervention")
        for field in ("valid","edge","old","write"):
            if len({r[field] for r in group.values()})!=1:
                raise ValueError("mismatched prefix or score denominator")
        for family,arms in FAMILIES.items():
            baseline = group["signed"]
            gains = {a:int(group[a]["ok10"])-int(baseline["ok10"]) for a in arms}
            pick = max(arms,key=gains.get)
            delta = {n:int(group[pick][n])-int(baseline[n]) for n in ("ok2","edge10","miss")}
            out.append(dict(scene=s,seed=k,index=i,choices=family,pick=pick,
                       valid=int(baseline["valid"]),edge=int(baseline["edge"]),
                       best=gains[pick],worst=min(gains.values()),**delta))
    return out


def aggregate(rows):
    merged = defaultdict(list)
    for x in rows:
        merged[(x["choices"],x["scene"],x["seed"])].append(x)
    records = []
    for (name,s,k),group in sorted(merged.items()):
        def total(field):
            return sum(x[field] for x in group)
        r = {field+"_pp":100.*total(field)/total("edge" if field=="edge10" else "valid")
             for field in ("best","worst","ok2","edge10","miss")}
        records.append(dict(choices=name,scene=s,seed=k,views=len(group),
                       switched=sum(x["best"]>0 for x in group),**r))
    return records


if __name__=="__main__":
    with (PUB/"matched_views.csv").open() as f:
        rows = detail(csv.DictReader(f))
    assert len(rows)==81*3*len(FAMILIES)
    values = aggregate(rows)
    macro = []
    for key in FAMILIES:
        g = [r for r in values if r["choices"]==key]
        assert len(g)==12
        macro.append(dict(choices=key,views=sum(q["views"] for q in g),switched=sum(q["switched"] for q in g),
                   **{n:mean(q[n] for q in g) for n in g[0] if n.endswith("_pp")}))
    for name,data in (("choices",values),("choices_summary",macro)):
        publish(PUB,name,data)
