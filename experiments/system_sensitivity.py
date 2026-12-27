"""Enumerate finite perturbations of the timing and quality summary. Descriptive only."""
from itertools import product
from statistics import mean,median
from pathlib import Path
from experiments.v3ag_audit import QUALITY,SCENES,LOWER
from experiments.v3bd_audit import read,close
import json
import sys

ROOT=Path(__file__).resolve().parents[1]/"results"


def contrast(values,arms):
    def series(members):
        stats={}
        for a in arms:
            q=[v[a] for v in members]
            stats[a]={k:mean(x[k] for x in q) for k in (*QUALITY,"close_pct")}
            stats[a]["seconds"]=sum(t["seconds"] for t in q)
        go=stats["go"]
        for name,r in stats.items():
            if name=="go":
                continue
            ratio=go["seconds"]/r["seconds"]
            good={k:(go[k]-r[k] if k in LOWER else r[k]-go[k])>0. for k in QUALITY}
            yield name,ratio,all(good.values()),go["close_pct"]>r["close_pct"],good
    summary={a:dict(total=len(values),time=0,quality=0,both=0,plus_near=0,min_ratio=1.e10,
            max_ratio=0.,loss={k:0 for k in QUALITY}) for a in arms if a!="go"}
    for sample in values:
        for a,ratio,good,near,passed in series(sample):
            r=summary[a]
            r["time"]+=int(ratio>=10.)
            r["quality"]+=int(good)
            r["both"]+=int(good and ratio>=10.)
            r["plus_near"]+=int(good and near and ratio>=10.)
            r["min_ratio"]=min(r["min_ratio"],ratio)
            r["max_ratio"]=max(r["max_ratio"],ratio)
            for k in QUALITY:
                r["loss"][k]+=int(not passed[k])
    return summary


def study(folder):
    table=read(folder/"raw_scores.csv")
    arms=sorted({q["arm"] for q in table})
    assert "go" in arms
    clock={(r["scene"],r["arm"],int(r["rep"])):r for r in table}
    assert len(clock)==len(table)==12*len(arms)
    group,scenes={},{}
    for s in SCENES:
        scenes[s]={}
        for j in range(3):
            group[s,j]={}
            for a in arms:
                q=clock[s,a,j]
                r={k:float(q[k]) for k in (*QUALITY,"close_pct")}
                r["seconds"]=float(q["process_s"])
                group[s,j][a]=r
        for a in arms:
            items=[group[s,j][a] for j in range(3)]
            scenes[s][a]={k:(median if k=="seconds" else mean)(q[k] for q in items) for k in items[0]}
    for q in read(folder/"raw_summary.csv"):
        a=q["arm"]
        close(q["process_s"],sum(scenes[s][a]["seconds"] for s in SCENES))
        for k in (*QUALITY,"close_pct"):
            close(q[k],mean(scenes[s][a][k] for s in SCENES))
    draws=[[scenes[s] for s in keys] for keys in product(SCENES,repeat=4)]
    trial=[[group[s,j] for s,j in zip(SCENES,run,strict=True)] for run in product(range(3),repeat=4)]
    pure=[[group[s,j] for s in SCENES] for j in range(3)]
    return dict(scene_draw=contrast(draws,arms),round_draw=contrast(trial,arms),whole_round=contrast(pure,arms))


if __name__=="__main__":
    assert __debug__
    print(json.dumps(study(ROOT/sys.argv[1]),indent=2,allow_nan=False))
