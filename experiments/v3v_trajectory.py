"""Offline evaluation of two sealed sets of keyframe poses on identical timestamps."""
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3v_poses import (SOURCE, ALT, OUT, read, digest, verify_track, pairs,
                                   SCENES, publish)
from splatgain.v3.tum import poses
from splatgain.v3.trajectory import evaluate


def compare():
    records = [read(ALT/"reports"/(s+".csv"))[0] for s in SCENES]
    for stamp in records:
        assert stamp["new"] == digest(ALT/"tracks"/(stamp["scene"]+".csv"))
        assert stamp["raw"] == digest(SOURCE/"tracks"/(stamp["scene"]+".csv"))
    rows = []
    for stamp in records:
        s = stamp["scene"]
        root = SOURCE/"data"/("rgbd_dataset_freiburg"+s)
        seq,_ = pairs(root)
        reference = poses(root,[q[0] for q in seq])
        ids = None
        for label,location in (("original",SOURCE),("revised",ALT)):
            history = verify_track(seq,read(location/"tracks"/(s+".csv")))
            keys = [i for i in sorted(history) if i%8==0 and seq[i][0] in reference]
            if ids is not None:
                assert ids == keys
            ids = keys
            A = np.stack([history[i] for i in keys])
            B = np.stack([reference[seq[i][0]] for i in keys])
            B = (A[0]@np.linalg.inv(B[0]))@B
            shift = np.linalg.norm(A[:,:3,3]-B[:,:3,3],axis=1)
            angle = np.degrees(Rotation.from_matrix(A[:,:3,:3].transpose(0,2,1)@B[:,:3,:3]).magnitude())
            row = dict(scene=s, arm=label, writes=stamp["writes"], matched=len(keys),
                       missing=int(stamp["writes"])-len(keys), **evaluate(A,B),
                       anchored_median_m=np.median(shift), anchored_p90_m=np.percentile(shift,90),
                       anchored_max_m=np.max(shift), angle_median_deg=np.median(angle),
                       angle_p90_deg=np.percentile(angle,90), angle_max_deg=np.max(angle))
            rows.append(row)
            print(label,s,row["ate_rmse_m"],row["anchored_p90_m"],row["angle_p90_deg"])
    publish(OUT,"graph",records)
    publish(OUT,"trajectory",rows)


if __name__ == "__main__":
    compare()
