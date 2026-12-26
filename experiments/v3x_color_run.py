"""Pair uniform and correspondence-aware colour fits with their frozen input maps."""
import sys
from statistics import mean
import torch
import cv2
from experiments.v3x_color import run, ARMS, PUB, read, publish, directory, SCENES, digest, FIXED


def gather():
    rows, cost, results = [], [], []
    for s in SCENES:
        for a in ARMS:
            parent = directory("smooth",s,a)
            ref, = read(parent/"quality.csv")
            for method in ("robust","uniform"):
                name = f"{method}_3_{a}"
                d = directory("smooth",s,name)
                m, = read(d/"sealed.csv")
                q, = read(d/"quality.csv")
                assert all(q[k]==ref[k] for k in FIXED)
                assert m["parent"]==ref["map_sha"] and q["map_sha"]==digest(d/"field.npz")
                assert q["mask_sha"]==ref["mask_sha"]==digest(d/"correct.bin")
                history = read(d/"refit.csv")
                assert len(history)==4
                assert all(float(z["objective"])<=float(y["objective"])*1.000001 for y,z in zip(history,history[1:]))
                cost.append(m)
                rows.append(dict(scene=s,arm=a,method=method,**{k:q[k] for k in
                    ("planned","views","missing","valid","ok10_pct","edge10_pct","mae_cm","capped_cm","miss_pct",
                     "psnr","ssim","lpips","points","map_sha","mask_sha")},
                    **{"delta_"+k:float(q[k])-float(ref[k]) for k in ("psnr","ssim","lpips")}))
    for a in ARMS:
        for method in ("uniform","robust"):
            for split in ("dev","training"):
                r = [v for v in rows if (v["scene"].startswith("1_") == (split=="dev")) and
                     v["method"]==method and v["arm"]==a]
                assert len(r)==(4 if split=="dev" else 3)
                out = dict(arm=a,method=method,split=split,scenes=len(r),**{
                    k:mean(float(q[k]) for q in r) for k in
                    ("points","ok10_pct","edge10_pct","mae_cm","miss_pct","psnr","ssim","lpips",
                     "delta_psnr","delta_ssim","delta_lpips")},
                    win_psnr=sum(float(z["delta_psnr"])>0 for z in r),
                    win_lpips=sum(float(z["delta_lpips"])<0 for z in r))
                results.append(out)
                print(split,method,a,out["psnr"],out["lpips"],flush=True)
    publish(PUB,"color",rows)
    publish(PUB,"color_receipts",cost)
    publish(PUB,"color_summary",results)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.09)
    if sys.argv[1]=="collect":
        gather()
    else:
        for name in ("robust","uniform"):
            run(sys.argv[1],ARMS,method=name)
