"""Score the same success mask, all original cameras and failures. Compare per scene first."""
from pathlib import Path
from statistics import mean
from hashlib import sha256
import os
import sys
import json
import cv2
import torch
import numpy as np

from experiments.v3l_score import evaluate, query_list, measured, read, publish, render, field
from experiments.v3o_controls import metric
from experiments.v3p_protocol import DATA, SCENES, TRAIN, digest

OUT = Path(__file__).resolve().parents[1] / "results/v3v"
CONTROL = (("go",0),("fusion",0),("anchor",0))
SUMMARY = ("points","mae_cm","capped_cm","ok2_pct","ok5_pct","ok10_pct","ok20_pct","edge10_pct",
           "miss_pct","close_pct","distant_pct","severe_hit_pct","psnr","ssim","lpips")


def source(s,a,k):
    return DATA/"external"/s if a == "go" else DATA/f"maps/{s}/{a}_{k}"


def base(s):
    ref, = [r for r in read(OUT/"anchors.csv") if r["scene"]==s]
    return ref


def validate(s, a, seed, row):
    ref = base(s)
    key = digest(DATA / "tracks" / (s+".csv"))
    example, = read(DATA / "external" / s / "verified.csv")
    old, = read(Path(os.environ["VU"]) / "run" / "external" / s / "verified.csv")
    assert all(example[q] == old[q] for q in ("sensor","writes","planned","skipped","width","height","binary","config","mapping"))
    assert example["track"] == row["track"] == key
    assert all(row[k]==ref[k] for k in ("queries","planned","views","valid","writes"))
    if a != "go":
        m = json.loads((source(s,a,seed)/"done.json").read_text())
        assert m["output_sha"] == row["map_sha"] and m["track_sha"] == key
    else:
        assert row["map_sha"] == example["sha"]


@torch.inference_mode()
def score(s, a, seed, net):
    dest = DATA/f"scores/{s}/{a}_{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    origin = source(s,a,seed)
    if not (dest/"summary.csv").exists():
        evaluate(s, a, seed, origin, dest, net, save_views=False)
    row, = read(dest/"summary.csv")
    validate(s,a,seed,row)
    if (dest/"masks.csv").is_file():
        assert read(dest/"masks.csv")[0]["sha"] == digest(dest/"correct.bin")
        return
    f,sha,_,_ = field(origin,a=="go")
    assert sha==row["map_sha"]
    parts = []
    views = [(i,q) for i,q in query_list(s) if q.pose is not None]
    for (i,q), ref in zip(views,read(dest/"per_view.csv"),strict=True):
        _,z = render(f,q)
        ok,gt,_ = measured(q)
        bits = (z[ok]>0)&(abs(z[ok]-gt)<=.10)
        assert i==int(ref["index"]) and bits.sum()==int(ref["ok10"])
        parts.append(np.packbits(bits))
    data = np.concatenate(parts).tobytes()
    (dest/"correct.bin").write_bytes(data)
    publish(dest,"masks",[dict(sha=sha256(data).hexdigest(),map_sha=sha)])


def collect(jobs, name, include_control=False):
    data = []
    for s in SCENES:
        for a,k in jobs:
            dest = DATA/f"scores/{s}/{a}_{k}"
            row, = read(dest/"summary.csv")
            validate(s,a,k,row)
            mask, = read(dest/"masks.csv")
            assert mask["sha"] == digest(dest/"correct.bin") and mask["map_sha"] == row["map_sha"]
            data.append(dict(scene=s,split="train" if s in TRAIN else "dev",arm=a,seed=k,
                             **{k:row[k] for k in ("planned","views","missing","writes","valid","map_sha","queries","track")},
                             mask=mask["sha"],**{k:float(row[k]) for k in SUMMARY}))
    records = []
    for split in ("dev","train"):
        for a in dict.fromkeys(j[0] for j in jobs):
            examples = [r for r in data if r["split"]==split and r["arm"]==a]
            scenes = sorted({r["scene"] for r in examples})
            assert len(scenes)==(4 if split=="dev" else 3)
            def macro(q):
                return mean(mean(x[q] for x in examples if x["scene"]==s) for s in scenes)
            records.append(dict(split=split, arm=a, scenes=len(scenes), seeds=len(examples)//len(scenes),
                                **{q:macro(q) for q in SUMMARY}))
            print(split,a,records[-1]["ok10_pct"],records[-1]["mae_cm"],records[-1]["psnr"])
    publish(OUT,name+"_tum",data)
    publish(OUT,name+"_macro",records)


if __name__=="__main__":
    os.chdir(DATA)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=="control":
        jobs = CONTROL
        model = metric()
        for s in SCENES:
            for a,k in jobs:
                score(s,a,k,model)
        assert DATA.name in ("aligned", "smooth")
        collect(jobs, "control" if DATA.name=="aligned" else "smooth_control")
    else:
        score(sys.argv[1],sys.argv[2],int(sys.argv[3]),metric())
