"""Export fixed replay, sensor-only arms and both elapsed-time cadences."""
import csv
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s4_table import COLUMNS,ROOMS,full

S6 = ROOT/"results/s6"
QUALITY = ("primary","equal","controls","duration","safe","priced","conditional","freedom","cap","cap_gate")
TIMED = tuple(prefix+str(seed) for prefix in ("budget","follow") for seed in (11,29,47))
HEAD = (*COLUMNS,"elapsed_ms","p95_ms","selected","changed","restored_points")


def read(root,suite,n):
    return json.loads((root/suite/(n+".json")).read_bytes())


def detail(doc,k):
    events = doc["arms"][k].get("events",[])
    if not events or k=="keep":
        return ("","","")
    return (sum(len(e["groups"]) for e in events),sum(e["changed"] for e in events),
            sum(e["retired"] for e in events))


def rows(root=S6):
    data = json.loads((root/"scores.json").read_bytes())["clips"]
    for n in ROOMS[:4]:
        for clock in ("arrival","final"):
            for row in full("frozen",n,clock,data[n][clock],True):
                yield (*row,"","","","","")
    for suite in QUALITY+TIMED:
        for n in ROOMS:
            doc = read(root,suite,n)
            arms = doc["arms"]
            for clock in ("arrival","final"):
                for row in full(suite,n,clock,{k:w[clock] for k,w in arms.items()},False):
                    yield (*row,"","",*detail(doc,row[4]))
            if suite in QUALITY:
                continue
            valid = sum(arms["keep"]["arrival"]["counts"]["10"])
            for k,series in doc["deadlines"].items():
                for rep,r in enumerate(series):
                    ms = doc["timing"][k][rep]["elapsed"]
                    for period in ("100","150"):
                        x,y = r[period]["correct"]
                        base = doc["deadlines"]["keep"][rep][period]["correct"]
                        u,v = x-base[0],y-base[1]
                        latest = sum(i==3*j+2 for j,i in enumerate(r[period]["latest"]))
                        yield (suite,"tracked",n,"deadline",k,valid,x,u,round(100*u/valid,7),
                            y,v,round(100*v/valid,7),"","","","",int(period),rep+1,latest,
                            round(float(np.mean(ms)),4),round(float(np.percentile(ms,95)),4),*detail(doc,k))


def export(path):
    with path.open("x",encoding="utf8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(HEAD)
        w.writerows(rows())


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    export(p.parse_args().output)
