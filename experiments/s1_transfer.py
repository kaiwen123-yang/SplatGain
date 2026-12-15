"""Score the registered four-arm mapping transfer. All queries retained."""
import argparse
import json
from pathlib import Path

import numpy as np

from s1_hires import ROOT, KEYS, Sequence, Tiled, _edges, evaluate, load_field, summarize, transitions
from splatgain.real.metrics import _ring


def paired(matrix):
    n = int(matrix.sum())
    gain = int(matrix[:,1].sum()-matrix[1,1])
    harm = int(matrix[1].sum()-matrix[1,1])
    return dict(n=n,gain=gain,harm=harm,net=gain-harm,transitions=matrix.tolist())


def comparisons(depths, q):
    valid = q.depth>0
    regions = dict(full=valid, edge=_edges(q.depth,valid,.1), object=valid & q.mask,
                   object_edge=valid & q.mask & _edges(q.depth,valid,.1), ring=valid & _ring(q.mask,3),
                   inner_contour=valid & q.mask & _ring(~q.mask,3))
    pairs = {}
    for old,new in (("B","C"),("C","C_track")):
        for cm in (10,5):
            key = f"{new}_minus_{old}_{cm}"
            pairs[key] = {}
            for name,mask in regions.items():
                table = transitions(depths[old][mask],depths[new][mask],q.depth[mask],cm/100) if mask.any() else np.zeros((4,4),int)
                pairs[key][name] = table
    return pairs


def run(seq,folder,renderer):
    report = json.loads((folder/"record.json").read_bytes())
    if seq.sha!=report["manifest"] or report["registration"]!="d68ed1d" or report["scale"]!=.256:
        raise ValueError("wrong control")
    arms = report["arms"]
    final = {}
    for name,arm in arms.items():
        with np.load(folder/name/"final.npz",allow_pickle=False) as f:
            field = {k:f[k] for k in KEYS}
        final[name] = load_field(None,field,arm["events"][-1],None)
    queries = seq.scoring()
    if len(queries)!=6:
        raise ValueError("expected all six queries")
    report["paired"] = {}
    for stage in ("prefix","final"):
        results = []
        views = {name:[] for name in arms}
        for i,q in enumerate(queries):
            end = 3*(i+1)
            if q.mask is None or q.size!=(480,640) or sum(float(m["timestamp"])<q.time for m in seq.maps)!=end:
                raise ValueError("invalid query protocol")
            T = np.asarray(report["first_inverse"])@q.pose
            T[:3,3] *= report["scale"]
            depths = {}
            for name,arm in arms.items():
                field = final[name]
                if stage=="prefix" and end<18:
                    field = load_field(folder/name,field,arm["events"][end-1],end)
                image,_,stats = renderer(field,q.K,T,q.size)
                view,depths[name] = evaluate(q,image,stats,len(field["ids"]))
                views[name].append(view)
                del image
            results.append(comparisons(depths,q))
        for name,values in views.items():
            arms[name][stage] = summarize(values)
            r = arms[name][stage]
            print(stage,name,r["counts"],r["regions"]["object"],r["psnr_db"],flush=True)
        totals = {}
        for key,regions in results[0].items():
            totals[key] = {}
            for region in regions:
                rows = [r[key][region] for r in results]
                totals[key][region] = dict(**paired(np.sum(rows,0)),per_view_net=[paired(v)["net"] for v in rows])
        report["paired"][stage] = totals
    for arm in arms.values():
        last = arm["prefix"]["views"][-1]
        other = arm["final"]["views"][-1]
        if last["sse"]!=other["sse"] or last["counts"]!=other["counts"]:
            raise ValueError("last prefix changed")
    report["both_positive"] = all(x["C_minus_B_10"]["full"]["net"]>0 for x in report["paired"].values())
    report["order"] = ["near","correct","far","miss"]
    report["device"] = renderer.device
    report["scope"] = "Meeting room, previously used for scale and retrieval. Fixed before mapping. No query optimization."
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sequence",type=Path,default=ROOT/"work/s1/metric/meetingroom/bee/sequence.json")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose fresh output")
    report = run(Sequence(args.sequence,1),args.folder,Tiled("cuda"))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(report,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
