"""Trace native registration through delivered fields and actual external camera matrices."""
from statistics import mean
from pathlib import Path
import sys

from experiments.v3ad_sensor import DEV,FAST,PUB,CONDITIONS,read,publish,digest

FIELDS = ("ok10_pct","ok2_pct","edge10_pct","miss_pct","mae_cm","psnr","ssim","lpips","bytes","points")


def report(variants):
    results = []
    for key in variants:
        records = read(PUB/f"{key}_chain.csv")
        quality = read(PUB/f"{key}_scores.csv")
        go = read(PUB/f"{key}_integrations.csv")
        poses = read(PUB/f"{key}_poses.csv")
        assert [r["scene"] for r in records]==[r["scene"] for r in go]==list(DEV)
        assert len(records)==4 and len(quality)==4+sum(int(x["accepted"]) for x in go)
        for h,c in zip(records,go,strict=True):
            d = FAST/key/"external"/h["scene"]
            assert digest(d/"chain.csv") and read(d/"chain.csv")==[h]
            assert h["track"]==digest(FAST/key/f"tracks/{h['scene']}.csv")
            assert h["map_id"]==digest(d/"field.sg16")
            assert h["raw_path_sha"]==digest(d/"registration.csv")
            if c["accepted"]=="1":
                assert int(h["writes"])==int(c["rows"]) and int(c["clock_exact"])==1
                assert digest(d/"mav0/gt_trajectory.csv")==c["input_sha"]
                assert digest(d/"goRun/gt_trajectory.csv-gs.csv")==c["export_sha"]
            for a in (r for r in quality if r["scene"]==h["scene"]):
                expected = d/("views.csv" if a["arm"]=="ours" else "goRun/per_view.csv")
                assert digest(expected)==a["table"]
                assert a["track"]==h["track"] and a["sensor"]==h["sensor"] and a["writes"]==h["writes"]
        for name in ("ours","go"):
            g = [q for q in quality if q["arm"]==name]
            f = [r for r in poses if r["mode"]=="all"]
            if not g:
                continue
            summary = dict(variant=key,method=name,scenes=len(g),requested=sum(int(q["scheduled"]) for q in records),
                     writes=sum(int(q["writes"]) for q in g),queries=sum(int(q["views"]) for q in g),
                     front_s=sum(float(q["front_process_s"]) for q in records),
                     chain_s=sum(float(q["total_process_s"]) for q in records) if name=="ours" else "",
                     anchored_cm=mean(float(r["anchor_cm"]) for r in f),
                     ate_cm=100.*mean(float(r["ate_rmse_m"]) for r in f),
                     **{k:mean(float(q[k]) for q in g) for k in FIELDS})
            results.append(summary)
    publish(PUB,"sparse" if len(variants)==3 else "panel",results)
    print(len(results),flush=True)


if __name__=="__main__":
    report(("orb8","orb_dense","sift8") if sys.argv[1:]==["sparse"] else list(CONDITIONS))
