"""First-camera map coordinates and trajectory alignment answer different questions."""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.v3_tum_guard import difference, verify_track, pairs, poses, read, save
from splatgain.v3.trajectory import evaluate


def errors(root, source, scene):
    path = root/f"rgbd_dataset_freiburg1_{scene}"
    packets,_ = pairs(path)
    truth = poses(path,[t for t,_,_ in packets])
    anchor = truth[packets[0][0]]
    for name in ("40","kf","guard"):
        est = verify_track(packets,read(source/f"{scene}_{name}/track.csv"))
        valid = [i for i in est if i%8==0 and packets[i][0] in truth]
        refs = [np.linalg.solve(anchor,truth[packets[i][0]]) for i in valid]
        maps = [est[i] for i in valid]
        m,rad = np.array([difference(x,y) for x,y in zip(refs,maps,strict=True)]).T
        yield dict(scene=scene,track=name,keyframes=len(valid),
                   first_rmse_m=float(np.sqrt(np.mean(m*m))),
                   first_rmse_deg=float(np.degrees(np.sqrt(np.mean(rad*rad)))),
                   **evaluate(maps,refs))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    save(a.output,[r for s in ("xyz","desk") for r in errors(a.root,a.source,s)])
