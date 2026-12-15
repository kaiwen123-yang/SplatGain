"""Single table of fixed choices, causal map trials, and matched latency replays."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s4_table import full,COLUMNS,ROOMS

S5 = ROOT/"results/s5"
STATIC = ("scores","retry_scores","duration","focus_scores","gate_scores")
TRACKED = ("timing","replicas","routing","long","lifetime","correction",
           "durable","bound","learned","safety","confirm")


def rows(root=S5):
    for suite in STATIC:
        archive = json.loads((root/(suite+".json")).read_bytes())["clips"]
        for n in ROOMS[:4]:
            for clock in ("arrival","final"):
                # S4 table uses fixed order: near, correct, far, miss, correct5.
                yield from full(suite,n,clock,archive[n][clock],True)
    primary = json.loads((root/"deadline.json").read_bytes())["clips"]
    for suite in TRACKED:
        for n in ROOMS:
            rec = json.loads((root/suite/(n+".json")).read_bytes())
            a = rec["arms"]
            for clock in ("arrival","final"):
                yield from full(suite,n,clock,{k:r[clock] for k,r in a.items()},False)
            if suite not in ("timing","confirm"):
                continue
            trial = primary[n]["arms"] if suite=="timing" else rec["deadlines"]
            valid = sum(a["keep"]["arrival"]["counts"]["10"])
            for k,results in sorted(trial.items()):
                for i,r in enumerate(results):
                    for period in ("100","150"):
                        ref = trial["keep"][i][period]["correct"]
                        result = r[period]
                        x,y = result["correct"]
                        u,v = x-ref[0],y-ref[1]
                        ready = sum(j==3*h+2 for h,j in enumerate(result["latest"]))
                        yield (suite,"tracked",n,"deadline",k,valid,x,u,round(100*u/valid,7),
                               y,v,round(100*v/valid,7),"","","","",int(period),i+1,ready)
    for n in ROOMS:
        rec = json.loads((root/"repeat"/(n+".json")).read_bytes())
        base = json.loads((root/"durable"/(n+".json")).read_bytes())
        valid = sum(base["arms"]["keep"]["arrival"]["counts"]["10"])
        trial = rec["deadlines"]
        for k,results in sorted(trial.items()):
            for i,r in enumerate(results):
                for period in ("100","150"):
                    ref = trial["keep"][i][period]["correct"]
                    x,y = r[period]["correct"]
                    u,v = x-ref[0],y-ref[1]
                    ready = sum(j==3*h+2 for h,j in enumerate(r[period]["latest"]))
                    yield ("repeat","tracked",n,"deadline",k,valid,x,u,round(100*u/valid,7),
                           y,v,round(100*v/valid,7),"","","","",int(period),i+1,ready)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    with a.output.open("x",encoding="utf8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows())
