"""Independent geometric endpoint readout for all traced binaries."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_external import align


def run(a):
    from experiments.s0_score import read_ply,to_field,Tiled,Sequence,camera,CLIPS,transitions
    render = Tiled(a.device)
    rows = []
    for key in "bcdefg":
        receipts = json.loads((a.source/f"external_{key}.json").read_bytes())
        for record in receipts:
            n, mode = record["room"],record["mode"]
            run = a.runs/f"sg-s8-trace-{key}"/n
            d = run/mode
            with (run/"mav0/gt_trajectory.csv").open() as f:
                stamps = [int(r[0]) for r in list(csv.reader(f))[1:]]
            used,dropped = align(stamps,(d/"run.log").read_text(errors="replace"),len(record["integrated"]))
            if ([record["given"][i] for i in used]!=record["integrated"] or
                    [record["given"][i] for i in dropped]!=record["shutdown"]):
                raise ValueError("changed integration or shutdown")
            ply, = (d/"gs/merged").glob("iteration_*/point_cloud.ply")
            seq = Sequence(a.work/CLIPS[n]/"sequence.json",1)
            raw = read_ply(ply)
            if len(raw)!=record["points"] or seq.sha!=record["manifest"]:
                raise ValueError("different scene or saved map")
            field = to_field(raw)
            origin = np.array(seq.maps[0]["T_wc"])[:3,3]
            tables = []
            for q in seq.scoring():
                T = camera(q,origin,1. if n=="bonn" else .256)
                image = render(field,q.K,T,q.size)[0]
                z = np.where(image[...,5]>0,image[...,5],np.inf)
                tables.append([transitions(z,z,q.depth,tol).sum(0) for tol in (.10,.05)])
            ten,five = np.sum(tables,0)
            rows.append(dict(run=key,room=n,mode=mode,integrated=len(used),dropped=len(dropped),
                             valid=ten.sum(),correct10=ten[1],correct5=five[1],near=ten[0],
                             far=ten[2],miss=ten[3],points=len(raw),ply=sha256(ply.read_bytes()).hexdigest()))
        print(key, len(rows),flush=True)
    return rows


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--source",type=Path,default=ROOT/"results/s8")
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("new receipt required")
    rows = run(a)
    with a.output.open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
