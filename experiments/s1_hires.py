"""Score frozen full-resolution RGB-D maps, once at each query and once at the end."""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s1_video_audit import CLIPS
from splatgain.decision import transitions
from splatgain.real.metrics import _edges
from splatgain.real.sequence import Sequence, digest
from splatgain.tiled import Tiled

KEYS = ("ids","center","orientation","log_scale","opacity_logit","rgb")


def load_field(folder, final, event, index):
    n = event["points"]
    field = {k:final[k][:n] for k in KEYS}
    if index is not None:
        with np.load(folder/f"prefix_{index}.npz",allow_pickle=False) as d:
            field.update(center=d["center"],rgb=d["rgb"])
    if digest(*(field[k] for k in KEYS))!=event["field_hash"]:
        raise ValueError("frozen field changed")
    return field


def evaluate(frame, image, timing, points):
    depth = np.where(image[...,5]>0,image[...,5],np.inf)
    if not np.isfinite(image).all() or np.any(image[...,5]<0):
        raise FloatingPointError("invalid render")
    sse = float(np.square(image[...,:3]-frame.rgb.astype(float)).sum())
    good = np.isfinite(frame.depth)&(frame.depth>0)
    masks = dict(full=good,edge=_edges(frame.depth,good,.1))
    if frame.mask is not None:
        masks["object"] = good&frame.mask
    counts = {}
    for k,keep in masks.items():
        counts[k] = {}
        for cm in (10,5):
            if keep.any():
                table = transitions(depth[keep],depth[keep],frame.depth[keep],cm/100)
                counts[k][str(cm)] = np.diag(table).tolist()
            else:
                counts[k][str(cm)] = [0]*4
    return dict(query=frame.uid, query_hash=frame.fingerprint, points=points,
                sse=sse, channels=frame.rgb.size, counts=counts.pop("full"), regions=counts,
                timing=timing), depth


def summarize(views):
    def combine(rows):
        return {cm:np.sum([r[cm] for r in rows],0).tolist() for cm in ("10","5")}
    counts = combine([v["counts"] for v in views])
    regions = {k:combine([v["regions"][k] for v in views]) for k in views[0]["regions"]}
    mse = math.fsum(v["sse"] for v in views)/sum(v["channels"] for v in views)
    times = [v["timing"]["total_ms"] for v in views]
    return dict(points=views[-1]["points"], valid=sum(counts["10"]),counts=counts,regions=regions,
                rgb_mse=mse,psnr_db=-10*math.log10(mse) if mse>0 else None,
                render_ms=sum(times), median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times,95)),device_bytes=max(v["timing"]["device_bytes"] for v in views),
                views=views)


def run_clip(root, snapshots, receipts, name, backend):
    folder = snapshots/name
    record = json.loads((folder/"record.json").read_text(encoding="utf8"))
    ext = json.loads((receipts/name/"receipt.json").read_text(encoding="utf8"))
    seq = Sequence(root/CLIPS[name]/"sequence.json",stride=1)
    if (record["inputs"]!=ext["inputs"] or seq.sha!=record["manifest"] or seq.sha!=ext["manifest"]
            or record["factor"]!=ext["factor"] or record["scene"]!=name or len(seq.maps)!=len(record["events"])):
        raise ValueError("manifest or external receipt mismatch")
    with np.load(folder/"final.npz",allow_pickle=False) as data:
        final = {k:data[k] for k in KEYS}
    final = load_field(folder, final, record["events"][-1], None)
    # All map states were finalized before this first read of scoring pixels.
    queries = seq.scoring()
    origin = np.array(record["origin"])
    rows = dict(prefix=[],final=[])
    pairs = {str(cm):np.zeros((4,4),np.int64) for cm in (10,5)}
    for i,q in enumerate(queries):
        end = 3*(i+1)
        if sum(float(f["timestamp"])<q.time for f in seq.maps)!=end or q.size!=(480,640):
            raise ValueError("query outside expected interval")
        prefix = load_field(folder,final,record["events"][end-1],end if end<len(seq.maps) else None)
        T = q.pose.copy()
        T[:3,3] = origin+record["factor"]*(T[:3,3]-origin)
        images = {}
        branches = [("prefix",prefix),("final",final)]
        for key, field in (branches if i%2==0 else branches[::-1]):
            image, _, stats = backend(field,q.K,T,q.size)
            view, images[key] = evaluate(q,image,stats,len(field["ids"]))
            rows[key].append(view)
        for cm,table in pairs.items():
            table += transitions(images["prefix"],images["final"],q.depth,int(cm)/100)
        if end==len(seq.maps):
            np.testing.assert_array_equal(images["prefix"],images["final"])
            if rows["prefix"][-1]["sse"]!=rows["final"][-1]["sse"]:
                raise AssertionError("identical final maps diverged")
    for key,views in rows.items():
        record[key] = summarize(views)
        r = record[key]
        print(name,key,r["counts"],r["psnr_db"],r["render_ms"],flush=True)
    record["prefix_to_final"] = {k:t.tolist() for k,t in pairs.items()}
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"work")
    p.add_argument("--receipts",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a fresh output")
    start = perf_counter_ns()
    backend = Tiled(a.device)
    report = dict(scope="Full-resolution given-pose SeedMap, map input hash-matched to external receipts.",
                  size_hw=[480,640],order=["near","correct","far","miss"],device=a.device,
                  backend_load_ms=(perf_counter_ns()-start)/1.e6, numpy=np.__version__,clips={})
    for name in CLIPS:
        report["clips"][name] = run_clip(a.root,a.folder,a.receipts,name,backend)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(report,f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    main()
