"""Run one fixed subpixel correspondence graph per source, then open held references."""
from pathlib import Path
import json
import os
from statistics import mean
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.v3h_stream_report import read, publish
from experiments.v3h_render import digest
from splatgain.v3.tum import poses, verify_track, pairs
from splatgain.v3.trajectory import evaluate

BASE = Path(os.environ["BASE"])
RUN = Path(os.environ["SG_RUN"])
ROOT = RUN/"camera"
OUT = RUN/"results/v3ak"
DEV = ("1_desk", "1_desk2", "1_xyz", "1_room")
TRACKS = {"smooth": BASE/"smooth", "orb4": BASE/"faster/orb4"}
OPTIONS = ("fixed", "individual", "shared", "weak")
BIN = RUN/"native/sgbundle"


def paths(key, arm):
    return TRACKS[key] if arm == "before" else ROOT/key/arm


def refit(key, s):
    original = TRACKS[key]
    d = ROOT/key/"prepared"/s
    d.parent.mkdir(exist_ok=True, parents=True)
    raw = original/f"data/rgbd_dataset_freiburg{s}"
    packets, _ = pairs(raw)
    source = original/f"external/{s}"
    check, = read(source/"verified.csv")
    track = original/f"tracks/{s}.csv"
    assert check["track"] == digest(track)
    receipt = d/"receipt.csv"
    if receipt.exists():
        rows = read(receipt)
        assert tuple(r["arm"] for r in rows) == OPTIONS
        for r in rows:
            assert r["binary"] == digest(BIN) and r["pose"] == digest(d/(r["arm"]+".csv"))
            assert r["parent"] == check["track"]
        return
    old = read(track)
    accepted = verify_track(packets, old)
    args = [BIN, raw, source/"mav0", d, "4", "256", "panel"]
    begin = time.perf_counter()
    log = subprocess.check_output(args, text=True)
    elapsed = time.perf_counter()-begin
    table = [json.loads(line) for line in log.splitlines()]
    assert tuple(r["arm"] for r in table) == OPTIONS
    assert all(len({q[k] for q in table}) == 1 for k in ("points", "views", "incidences", "supported", "multi"))
    ids = sorted(i for i in accepted if i % 8 == 0)
    assert len(ids) == int(check["writes"])
    outputs = []
    for q in table:
        arm = q["arm"]
        home = paths(key, arm)
        (home/"tracks").mkdir(exist_ok=True, parents=True)
        if not (home/"data").exists():
            try:
                (home/"data").symlink_to(original/"data", target_is_directory=True)
            except FileExistsError:
                pass
        assert (home/"data").samefile(original/"data")
        target = home/f"external/{s}"
        stage = target/"mav0"
        stage.mkdir(parents=True, exist_ok=True)
        for name in ("rgb0", "depth0"):
            if not (stage/name).exists():
                (stage/name).symlink_to(source/"mav0"/name, target_is_directory=True)
            assert (stage/name).samefile(source/"mav0"/name)
        file = d/f"{arm}.csv"
        payload = read(file)
        assert len(payload) == len(ids) == q["views"]
        (stage/"gt_trajectory.csv").write_bytes(file.read_bytes())
        trace = read(track)
        positions = {int(r["index"]): r for r in trace}
        moves = []
        for i, row in zip(ids, payload, strict=True):
            assert int(row["timestamp"]) == round(packets[i][0]*1.e9)
            pose = np.eye(4)
            pose[:3, 3] = [float(row["p"+axis]) for axis in "xyz"]
            pose[:3, :3] = Rotation.from_quat([float(row["q"+axis]) for axis in "xyzw"]).as_matrix()
            delta = np.linalg.inv(accepted[i])@pose
            assert np.isfinite(delta).all()
            if i == ids[0]:
                assert np.allclose(delta, np.eye(4), rtol=0., atol=1.e-8)
            moves.append(np.linalg.norm(delta[:3, 3]))
            positions[i]["T_wc"] = json.dumps(pose.tolist(), separators=(",", ":"))
        assert set(verify_track(packets, trace)) == set(accepted)
        publish(home/"tracks", s, trace)
        new = digest(home/f"tracks/{s}.csv")
        publish(target, "verified", [dict(scene=s, track=new, sensor=check["sensor"], writes=len(ids))])
        outputs.append(dict(source=key, scene=s, **q, mean_step_mm=1000*mean(moves), max_step_mm=1000*max(moves),
                            pose=digest(file), track=new, parent=check["track"], sensor=check["sensor"],
                            binary=digest(BIN), panel_overlap_s=elapsed))
    publish(d, "receipt", outputs)
    print(key, s, len(ids), table[0]["incidences"], table[0]["multi"], round(elapsed, 3), flush=True)


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    results, meta, aggregate = [], [], []
    for key in TRACKS:
        for s in DEV:
            root = TRACKS[key]
            packets = pairs(root/f"data/rgbd_dataset_freiburg{s}")[0]
            rc = read(ROOT/key/f"prepared/{s}/receipt.csv")
            assert [r["arm"] for r in rc] == list(OPTIONS)
            meta.extend(rc)
            ref = poses(root/f"data/rgbd_dataset_freiburg{s}", [c[0] for c in packets])
            used = None
            for a in ("before", *OPTIONS):
                home = paths(key, a)
                traj = verify_track(packets, read(home/f"tracks/{s}.csv"))
                ids = [i for i in sorted(traj) if i % 8 == 0 and packets[i][0] in ref]
                if used is None:
                    used = ids
                assert ids == used
                v = np.stack([traj[i] for i in ids])
                truth = np.stack([ref[packets[i][0]] for i in ids])
                anchored = v[0]@np.linalg.inv(truth[0])@truth
                e = np.linalg.norm(anchored[:, :3, 3]-v[:, :3, 3], axis=1)
                angles = Rotation.from_matrix((np.linalg.inv(anchored)@v)[:, :3, :3]).magnitude()
                r = evaluate(v, truth)
                results.append(dict(source=key, scene=s, arm=a, matched=len(ids),
                                    ate_cm=100*r["ate_rmse_m"], rpe_cm=100*r["rpe_translation_rmse_m"],
                                    rpe_deg=np.rad2deg(r["rpe_rotation_rmse_rad"]),
                                    anchor_cm=100*np.sqrt(np.mean(e**2)),
                                    median_angle_deg=np.rad2deg(np.median(angles))))
        for a in ("before", *OPTIONS):
            records = [r for r in results if r["arm"] == a and r["source"] == key]
            assert len(records) == 4
            aggregate.append(dict(source=key, arm=a, matched=sum(r["matched"] for r in records),
                **{k: mean(float(q[k]) for q in records) for k in
                   ("ate_cm", "rpe_cm", "rpe_deg", "anchor_cm", "median_angle_deg")}))
    assert len(meta) == 32 and len(results) == 40
    publish(OUT, "receipts", meta)
    publish(OUT, "trajectories", results)
    publish(OUT, "mean", aggregate)
    for r in aggregate:
        print(r["source"], r["arm"], r["matched"], *[round(r[k], 4) for k in ("ate_cm","rpe_cm","anchor_cm")])


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "collect":
        collect()
    else:
        assert sys.argv[1] in TRACKS and sys.argv[2] in DEV
        refit(sys.argv[1], sys.argv[2])
