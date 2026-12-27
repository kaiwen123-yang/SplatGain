"""Compare the portable example twice, including a fresh public download with a matching digest."""
from pathlib import Path
import json
import os
import cv2
import numpy as np
from experiments.sgnet_check import inspect,verify_field
from experiments.v3bk_tracks import PRIOR,digest,publish
from splatgain.v3x_compact import unpack

ROOT=Path(os.environ["SG_RUN"])
MODEL="au_joint_11.sgnet"
CASES=(("original","portable_1",ROOT/"inference/weights"),("download","portable_download",ROOT/"tmp/public_weight"))
OUT=ROOT/"results/v3aw/release"


def main():
    import torch
    from experiments.v3x_export import query_list,metric
    from experiments.v3ag_maps import score_one,queries
    os.chdir(PRIOR)
    query_list.cache_clear()
    inputs=queries("1_desk")
    assert len(inputs)==14
    net=metric()
    OUT.mkdir(parents=True,exist_ok=True)
    reports=[]
    original={}
    with torch.inference_mode():
        for label,folder,location in CASES:
            meta=inspect(MODEL,(location/MODEL).read_bytes())
            d=ROOT/"tmp"/folder
            info=verify_field(d,meta)
            values=json.loads((d/"mapping.json").read_text())
            assert info["writes"]==info["scheduled"]==72
            q=unpack((d/"result/field.sg16").read_bytes())
            cam=np.fromfile(d/"result/poses.f32","<f4").astype("d")
            if not reports:
                first=q
                pose=cam
            assert first.shape==q.shape and pose.shape==cam.shape
            delta=np.linalg.norm(q[:,:3]-first[:,:3],axis=1)
            observation=score_one("1_desk",d/"result",net,inputs,original)
            row=dict(arm=label,scene="1_desk",**info,model=meta["sha256"],
                 **{k:values[k] for k in ("source","camera","sensor","action","pose_sha","weights","owner","output_bytes")},
                 center_mean_um=1.e6*delta.mean(),center_max_mm=1000.*delta.max(),
                 center_different=int((delta>0.).sum()),peak_different=int((q[:,10]!=first[:,10]).sum()),
                 color_different=int((q[:,11:]!=first[:,11:]).any(1).sum()),max_pose=abs(cam-pose).max(),**observation)
            assert digest(d/"result/views.csv")==row["table"]
            stable=ROOT/"inference"/"downloads"/(label+".csv")
            stable.parent.mkdir(parents=True,exist_ok=True)
            if not stable.exists():
                os.link(d/"result/views.csv",stable)
            assert row["table"]==digest(stable)
            reports.append(row)
        assert all(reports[0][k]==reports[1][k] for k in ("model","source","camera","sensor","weights","owner","points"))
    publish(OUT,"replay",reports)
    for r in reports:
        print(r["arm"],r["center_mean_um"],r["center_max_mm"],r["max_pose"],r["peak_different"],
              r["color_different"],r["net"],r["ok10_pct"],r["psnr"],flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    main()
