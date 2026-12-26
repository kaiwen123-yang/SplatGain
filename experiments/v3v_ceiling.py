"""What can the actual proposal set achieve? Hindsight diagnostics only."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean
from experiments.v3h_stream_report import publish


def summarize():
    d = Path(__file__).resolve().parents[1]/"results/v3v"
    with (d/"branches.csv").open() as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == 10240
    groups = defaultdict(dict)
    for r in raw:
        if int(r["legal"]):
            key = (r["role"],r["scene"],int(r["index"]),int(r["h"]))
            assert r["action"] not in groups[key]
            groups[key][r["action"]] = r
    rows = []
    for (role,s,i,h),choices in groups.items():
        selected, = [a for a,r in choices.items() if int(r["selected"])]
        valid = {int(r["valid"]) for r in choices.values()}
        assert len(valid)==1 and "D" in choices
        net = {a:100*(int(r["corrected"])-int(r["lost"]))/int(r["valid"]) for a,r in choices.items()}
        best = max(net.values())
        basic = max(v for a,v in net.items() if a in ("D","L","A","B"))
        rows.append(dict(role=role,scene=s,index=i,h=h,accepted=selected!="D",
                         ceiling=best,single=basic,actual=net[selected],complement=int(best>basic),
                         beats=int(best>0),changed=any(int(r["changed_followers"]) for r in choices.values()),
                         positive=int(net[selected]>0),negative=int(net[selected]<0)))
    reported = []
    for role in ("train","diagnostic"):
        for h in (5,7,11,15):
            data = [r for r in rows if r["role"]==role and r["h"]==h]
            assert len(data)==(288 if role=="train" else 32)
            record = dict(role=role,h=h,states=len(data),
                          **{k+"_pp":mean(r[k] for r in data) for k in ("ceiling","single","actual")},
                          **{k:sum(r[k] for r in data) for k in ("complement","beats","changed","accepted","positive","negative")})
            reported.append(record)
    publish(d,"ceiling",reported)


if __name__=="__main__":
    summarize()
