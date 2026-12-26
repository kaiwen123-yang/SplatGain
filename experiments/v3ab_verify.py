"""Validate stored native outputs against the registered Python outputs before a timing study."""
from pathlib import Path
import os
import json
import sys
import numpy as np
import cv2
import torch
from experiments.v3x_clock import BASE,SMOOTH,SCENES
from experiments.v3x_export import metric,readout,read,publish,digest
from splatgain.v3x_compact import unpack,normals

PUB = Path(__file__).resolve().parents[1]/"results/v3ab"
NATIVE = BASE/"native"
REFERENCE = BASE/"bench/spacing/r0"
SPECS = {"once4":(4,1),"photo3":(3,3),"photo4":(4,3),"photo5":(5,3)}
LIMITS = dict(ok10_pct=.1,mae_cm=.1,psnr=.1,ssim=.005,lpips=.005)


def correspondence(scene,label,d):
    path = d/"field.sg16"
    own = json.loads((d/"measurement.json").read_text())
    ref = REFERENCE/scene/label
    original = json.loads((ref/"clock.json").read_text())
    assert (own["stride"],own["steps"])==SPECS[label]
    assert all(own[x]==original[x] for x in ("sensor","writes","points","output_bytes"))
    assert own["camera_csv"]==digest(SMOOTH/f"external/{scene}/mav0/gt_trajectory.csv")
    assert own["output_bytes"]==path.stat().st_size and own["map_id"]==digest(path)
    assert original["map_id"]==digest(ref/"field.sg16")
    a,b = [unpack(q.read_bytes()) for q in (path,ref/"field.sg16")]
    assert a.shape==b.shape and len(a)==own["points"] and np.isfinite(a).all()
    delta = 1000.*np.linalg.norm(a[:,:3]-b[:,:3],axis=1)
    diff = abs(a-b)
    angle = np.rad2deg(np.arccos(abs((normals(a)*normals(b)).sum(1)).clip(0.,1.)))
    return dict(scene=scene,label=label,our_id=own["map_id"],prior_id=original["map_id"],sensor=own["sensor"],
             camera=own["camera_csv"],points=len(a),file_bytes=path.stat().st_size,
             center_mean_mm=delta.mean(),center_p99_mm=np.percentile(delta,99.),center_max_mm=delta.max(),
             center_over_1mm=int((delta>1.).sum()),mean_orientation_deg=angle.mean(),max_orientation_deg=angle.max(),
             scale_mean_mm=1000.*diff[:,7:10].mean(),scale_max_mm=1000.*diff[:,7:10].max(),
             opacity_mean=diff[:,10].mean(),opacity_max=diff[:,10].max(),
             color_mean=diff[:,11:].mean(),color_max=diff[:,11:].max())


def compare_to_python(scene,label,own):
    ref, = read(REFERENCE/scene/label/"summary.csv")
    for k in ("views","planned","missing","valid"):
        assert int(own[k])==int(ref[k])
    diff = {k:float(own[k])-float(ref[k]) for k in LIMITS}
    return dict(**{"delta_"+k:v for k,v in diff.items()},
                passes=int(all(np.isfinite(diff[k]) and abs(diff[k])<=limit for k,limit in LIMITS.items())))


def verify(name):
    assert name.isalnum()
    folder = NATIVE/name
    os.chdir(SMOOTH)
    PUB.mkdir(parents=True,exist_ok=True)
    model = metric()
    stats = []
    for scene in SCENES:
        for label in SPECS:
            d = folder/scene/label
            rec = correspondence(scene,label,d)
            score = readout(scene,d,model)
            report = compare_to_python(scene,label,score)
            row = dict(**rec,**report,**score,views_sha=digest(d/"views.csv"))
            stats.append(row)
            print(scene,label,report,flush=True)
    publish(PUB,"parity_"+name,stats)
    passed = sum(int(r["passes"]) for r in stats)
    assert len(stats)==16 and sum(r["views"] for r in stats)==324
    print("accepted",passed,flush=True)
    if passed!=16:
        raise ValueError("quality gate failed")


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    verify(sys.argv[1])
