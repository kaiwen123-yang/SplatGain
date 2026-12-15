"""One-shot action effects on exactly matched C maps. No new-office queries."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import room,FOLDS,Tiled
from experiments.s2_inputs import write
from experiments.s1_hires import evaluate,summarize
from splatgain.birth import controls,CONTROLS
from splatgain.decision import transitions


def query_pose(q,rec,seq):
    origin = np.array(seq.maps[0]["T_wc"])[:3,3]
    pose = q.pose.copy()
    pose[:3,3] = origin+rec["factor"]*(pose[:3,3]-origin)
    return pose


def compact(views):
    total = summarize(views)
    del total["views"]
    total["paired"] = {cm:np.sum([r["paired"][cm] for r in views],0).tolist() for cm in ("5","10")}
    total["per_view"] = [[r["query"],r["counts"]["10"][1],r["counts"]["5"][1],r["points"]]
                         for r in views]
    return total


def compare(maps,backend,q,pose):
    rows = {}
    for name,field in maps.items():
        image,_,stats = backend(field,q.K,pose,q.size)
        row,z = evaluate(q,image,stats,len(field["ids"]))
        if name=="keep":
            old = z
        row["paired"] = {str(cm):transitions(old,z,q.depth,cm/100) for cm in (10,5)}
        rows[name] = row
    return rows


def run(root,name,backend):
    rec,seq,frames,prefixes = room(root,name)
    views = {k:[] for k in CONTROLS}
    exposed,extra = [],[]
    for i,(field,reg) in enumerate(prefixes):
        f = frames[3*i+2]
        old = backend(field,f.K,f.pose,f.size)[0][...,5]
        options = controls(field,reg,f,old)
        exposed.append(int((reg>=0).sum()))
        extra.append(len(options["add"]["ids"])-len(field["ids"]))
        q = seq._read(seq.queries[i],True)
        if q.time<=f.time:
            raise ValueError("chronology")
        for key,row in compare(options,backend,q,query_pose(q,rec,seq)).items():
            views[key].append(row)
    results = {k:compact(v) for k,v in views.items()}
    print(name,{k:r["counts"]["10"][1]-results["keep"]["counts"]["10"][1] for k,r in results.items()},flush=True)
    return dict(exposed=exposed,additional=extra,arms=results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose new output")
    backend = Tiled(a.device)
    write(a.output,dict(scope="Single update on latest birth cohort. Rows keep, columns intervention.",
                        device=a.device,clips={k:run(a.work,k,backend) for k in (*FOLDS,"meeting")}))
