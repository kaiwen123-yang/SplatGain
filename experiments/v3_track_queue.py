"""CPU replay of C3/C3W/C4/C5/C7 with independent scene workers and restart.

Run after freezing C0 with v3_tum_track.py --holdout 40. The audit mode
checks old traces without claiming the producing source or inputs are known.
A newly published stage records input and implementation checksums for safe
resume. Failed attempts and their logs stay separate from published results.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from splatgain.v3.tum import pairs, verify_track

ARMS = ("C3", "C3W", "C4", "C5", "C7")


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def implementation():
    items = ["src/splatgain/"+n+".py" for n in ("odometry", "stream", "seedmap", "v3_track",
             "v3_track_ba", "v3_track_loop", "v3/tum", "v3/trajectory")]
    items += ["experiments/v3_track.py", "experiments/v3_track_loop.py"]
    return sha256("".join(checksum(ROOT/n) for n in items).encode()).hexdigest()


def verify(folder, packets, arm):
    rows = read(folder/"track.csv")
    poses = verify_track(packets, rows)
    if not poses or 0 not in poses:
        raise ValueError("missing origin")
    p = np.stack(list(poses.values()))
    if (p.shape != (len(poses), 4, 4) or not np.isfinite(p).all() or
            not np.allclose(p[:, 3], [0., 0., 0., 1.]) or
            not np.allclose(p[:, :3, :3].transpose(0, 2, 1) @ p[:, :3, :3], np.eye(3), atol=1.e-5) or
            (np.linalg.det(p[:, :3, :3]) <= 0).any()):
        raise ValueError("invalid SE(3) output")
    metrics, = read(folder/"metrics.csv")
    if (int(metrics["attempted"]) != len(rows) or int(metrics["accepted"]) != len(poses)
            or metrics.get("arm", "C0") != arm):
        raise ValueError("trajectory and status counts disagree")
    if arm != "C0":
        events = read(folder/"events.csv")
        if arm != "C7":
            if [int(r["index"]) for r in events] != list(range(0, len(packets), 8)):
                raise ValueError("missing map trigger including rejected input")
            if arm == "C5":
                expected = [int(r["index"]) for r in events if r.get("ba") == "accept"]
                revisions = folder/"revisions.csv"
                actual = [int(r["index"]) for r in read(revisions)] if revisions.exists() else []
                if actual != expected:
                    raise ValueError("missing or reordered BA revisions")
        elif sum(r["status"] == "closure" for r in rows) != int(metrics["closed"]):
            raise ValueError("missing closure receipt")
    return dict(attempted=len(rows), accepted=len(poses), rejected=len(rows)-len(poses))


def output_hashes(folder):
    return {p.name: checksum(p) for p in sorted(folder.glob("*.csv"))}


def launch(scene, root, input_path, arm, scratch):
    """All heavy computation runs in a single-threaded worker subprocess."""
    cmd = [sys.executable, "-B"]
    if arm == "C7":
        (scratch/"C5").mkdir()
        shutil.copyfile(input_path, scratch/"C5"/"track.csv")
        cmd.extend(["experiments/v3_track_loop.py", str(root), "--source", str(scratch)])
    else:
        cmd.extend(["experiments/v3_track.py", str(root), "--base", str(input_path),
                    "--folder", str(scratch), "--arms", arm])
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with (scratch/"run.log").open("xb") as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def stage(scene, root, packets, base, folder, arm, retries, audit):
    target = folder/arm
    source = (folder/"C5" if arm == "C7" else base)/"track.csv"
    if audit:
        return dict(state="audited", attempts=0, **verify(target, packets, arm))
    stamp = dict(scene=scene, arm=arm, source=checksum(source), code=implementation(),
                 rgb=checksum(root/"rgb.txt"), depth=checksum(root/"depth.txt"),
                 reference=checksum(root/"groundtruth.txt"))
    if target.exists():
        info = verify(target, packets, arm)
        receipt = json.loads((target/"receipt.json").read_text())
        if receipt != dict(inputs=stamp, outputs=output_hashes(target)):
            raise ValueError("resume mismatch; preserve run and choose another folder")
        return dict(state="resumed", attempts=0, **info)
    attempts = folder/"attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    for k in range(retries+1):
        trial = Path(tempfile.mkdtemp(prefix=arm+"_", dir=attempts))
        try:
            launch(scene, root, source, arm, trial)
            info = verify(trial/arm, packets, arm)
            fresh = dict(inputs=stamp, outputs=output_hashes(trial/arm))
            (trial/arm/"receipt.json").write_text(json.dumps(fresh, indent=2)+"\n", encoding="utf8")
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            (trial/"failure.txt").write_text(str(error)+"\n", encoding="utf8")
            if k == retries:
                raise
        else:
            if target.exists():
                raise FileExistsError("concurrent publication")
            (trial/arm).rename(target)
            return dict(state="completed", attempts=k+1, **info)


def replay(scene, args):
    key = "1_"+scene if scene in ("desk", "xyz") else scene
    root = (args.root/("rgbd_dataset_freiburg"+key)).resolve()
    base = (args.base/(scene+"_40")).resolve()
    folder = (args.source/scene).resolve()
    packets, _ = pairs(root)
    rows = [dict(scene=scene, arm="C0", state="audited", attempts=0, **verify(base, packets, "C0"))]
    for arm in args.arms:
        info = stage(scene, root, packets, base, folder, arm, args.retries, args.audit)
        rows.append(dict(scene=scene, arm=arm, **info))
        print(scene, arm, info["state"], info["accepted"], flush=True)
    return rows


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+", choices=("desk", "xyz", "1_room", "1_desk2",
                                                "2_xyz", "2_desk", "3_long_office_household"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--audit", action="store_true", help="inspect only, including prior non-queue runs")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if len(set(args.arms)) != len(args.arms):
        p.error("repeated arm")
    if "C7" in args.arms and "C5" in args.arms and args.arms.index("C5") > args.arms.index("C7"):
        p.error("C5 must precede C7")
    if args.workers < 1 or args.retries < 0 or len(set(args.scenes)) != len(args.scenes):
        p.error("need positive workers, nonnegative retries and distinct scenes")
    receipts, bad = {}, []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(replay, name, args): name for name in args.scenes}
        for job in as_completed(jobs):
            scene = jobs[job]
            try:
                receipts[scene] = job.result()
            except Exception as error:
                bad.append(scene)
                print(scene, type(error).__name__, str(error), file=sys.stderr)
    if receipts:
        save(args.output, [r for scene in args.scenes for r in receipts.get(scene, [])])
    if bad:
        raise SystemExit("failed scenes: "+", ".join(bad))
