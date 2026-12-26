"""Change only colour on sealed Gaussian fields and require unchanged geometry readouts."""
import os
import sys
from pathlib import Path
import time

import torch
import cv2
from experiments.v3w_data import read,publish,digest,load,directory,on_disk,DOMAIN,SCENES
from experiments.v3w_deploy import write
from experiments.v3w_quality import metric, evaluate
from splatgain.v3x_color import refine

PUB = Path(__file__).resolve().parents[1]/"results/v3x"
ARMS = ("both2","both3","both5","both8")
FIXED = ("points","valid","hits","ok2_pct","ok5_pct","ok10_pct","edge10_pct","miss_pct","mae_cm")


def run(s, modes, *, domain="smooth", method="robust", steps=3, verify=True):
    if method not in ("robust","uniform"):
        raise ValueError(method)
    os.chdir(DOMAIN[domain])
    sensors,info = load(domain,s)
    lp = metric() if verify else None
    for a in modes:
        tag = f"{method}_{steps}_"+a
        d = directory(domain,s,a)
        source, = read(d/"sealed.csv")
        assert source["map_sha"]==digest(d/"field.npz") and source["sensor"]==info["sensor"]
        field = on_disk(d)
        out = directory(domain,s,tag)
        if not (out/"sealed.csv").is_file():
            torch.cuda.synchronize()
            start = time.monotonic()
            update,rows = refine(field,sensors,steps=steps,mode="depth" if method=="robust" else "uniform",
                                 robust_scale=.18 if method=="robust" else None)
            torch.cuda.synchronize()
            elapsed = time.monotonic()-start
            assert torch.equal(field[:,:11],update[:,:11])
            meta = dict(weights=source["weights"],parent=source["map_sha"],method=method,steps=steps,
                        init_objective=rows[0]["objective"],final_objective=rows[-1]["objective"],
                        mean_change=rows[-1]["rgb_change"],active=rows[-1]["observed"],color_seconds=elapsed)
            write(update,info,tag,meta)
            publish(out,"refit",rows)
            print("adapted",s,a,method,elapsed,rows[0],rows[-1],flush=True)
        else:
            assert read(out/"sealed.csv")[0]["parent"]==source["map_sha"]
        if not verify:
            continue
        before, = read(d/"quality.csv")
        evaluate(domain,s,tag,lp)
        after, = read(out/"quality.csv")
        assert all(before[k]==after[k] for k in FIXED)
        assert (d/"correct.bin").read_bytes()==(out/"correct.bin").read_bytes()
        print("fixed geometry",s,tag,*[(k,float(after[k])-float(before[k])) for k in ("psnr","ssim","lpips")],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    run(sys.argv[1],sys.argv[2:] or ARMS)
