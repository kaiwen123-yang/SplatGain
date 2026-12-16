"""Small offline S9 explorer. The public file contains numbers only."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.s9_report import ROOMS, read, collect, CLOCKS, ARMS

KEYS = ["all_ok10","all_ok5","all_ok2","obj_ok10","obj_ok5","edge_ok10","all_near","all_miss"]
LABELS = ["全图 10 cm","全图 5 cm","全图 2 cm","物体 10 cm","物体 5 cm","深度边缘 10 cm","过近","漏面"]


def pack(source):
    _, total, matched = collect(source)
    area = read(source/"coverage.csv")
    entries = {}
    for room in ROOMS:
        arms = {}
        for prefix in ("","prealign_"):
            for item in read(source/f"{prefix}scores_{room}.csv"):
                key = (item["query"],item["clock"],item["arm"])
                arms[key] = [int(item[k]) if item[k] else None for k in KEYS]
        clock = {int(r["step"]):float(r["timestamp"]) for r in
                 read(source/f"prealign_events_{room}.csv") if r["arm"]=="standard"}
        views = []
        for i,q in enumerate(sorted({q for q,c,k in arms})):
            datum = []
            for a in ARMS:
                for c in CLOCKS:
                    datum.append([x-y if y is not None else None for x,y in zip(
                        arms[q,c,a],arms[q,c,"standard"],strict=True)])
            boxes = {}
            for row in area:
                if row["room"]==room and row["query"]==q:
                    k = row["method"]+row["side"]+"x"+row["count"]
                    boxes[k] = [row["uid"],[list(map(int,p.split(","))) for p in row["xy"].split()],
                                int(row["side"]),int(row["selected_births"]),
                                int(row["selected_q_sigma8"]),int(row["delta_obj_ok10"])]
            views.append([q,round(clock[i*3+2]-clock[0],3),datum,boxes])
        entries[room] = views
    return dict(arms=ARMS,metrics=LABELS,rooms=entries,total=total,matched=matched)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"results/s9")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    payload = json.dumps(pack(a.source),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8",newline="") as f:
        f.write(template.replace("/*DATA*/null",payload.replace("</","<\\/")))
