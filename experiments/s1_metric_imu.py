"""Check trajectory units against a separate sensor on three development recordings."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_metric_data import cache
from splatgain.real import vista

INPUTS = {
    "vista": ("real/vista", "94c1dd73e913c5c4402ff24cf28479cb7bf3d7692c44573c15ed47d35a120fa0"),
    "hall": ("b2/extra/vista_new", "84184246231186c57c24623b4f94424db4aea296612be5669a852c64e60ed5b0"),
    "kitchen": ("b3/extra/vista_b3", "22563004c2b473d4b9c6b66f5639edb9e3b19c499305d25433671b5fcf7f7204"),
}


def load(root, name, download):
    folder, expected = INPUTS[name]
    clip = root / folder
    scene = json.loads((clip / "sequence.json").read_bytes())["scene"]
    url = f"https://huggingface.co/datasets/shaniaguo/VisTa3D/resolve/{vista.REV}/{scene}/accelerometer.csv"
    path = root / f"s1/metric/imu/{name}.csv"
    cache(path, url, download, expected)
    imu = np.loadtxt(path, delimiter=",", skiprows=1)
    trajectory = np.loadtxt(clip / "CameraTrajectory.txt")
    with (clip / "frames.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    matches = vista.match_frames([r["wallclock_iso"] for r in rows], trajectory)
    ts = np.array([float(rows[i]["device_ts_ms"]) for i, _, _ in matches])
    if not (np.all(np.diff(ts) > 0) and np.all(np.diff(imu[:, 0]) > 0)
            and imu[0, 0] < ts[0] - 40 and imu[-1, 0] > ts[-1] + 40):
        raise ValueError("Insufficient IMU span or nonmonotonic sampling")
    t = (ts - ts[0]) / 1000.
    imu[:, 0] = (imu[:, 0] - ts[0]) / 1000.
    hashes = {file.name: sha256(file.read_bytes()).hexdigest()
              for file in [clip / "CameraTrajectory.txt", clip / "frames.csv", path]}
    return t, trajectory[:, 1:4], trajectory[:, 4:], imu, hashes


def orientations(t, quat, grid):
    """Interpolate nearby rotations along the short quaternion arc."""
    unit = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    flip = np.sum(unit[1:] * unit[:-1], axis=1) < 0
    unit[1:] *= np.cumprod(np.where(flip, -1., 1.))[:, None]
    q = np.column_stack([np.interp(grid, t, a) for a in unit.T])
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], axis=1).reshape(-1, 3, 3)


def inertial_pairs(t, position, quaternion, imu, lag, offset):
    """Integrate the hat function on each pair of adjacent intervals."""
    rotation = orientations(t, quaternion, t)
    grid = np.unique(np.r_[t, imu[(imu[:, 0] > t[0]) & (imu[:, 0] < t[-1]), 0]])
    mid = (grid[:-1]+grid[1:]) / 2
    R = orientations(t, quaternion, mid)
    accel = np.column_stack([np.interp(mid+offset, imu[:, 0], a) for a in imu[:, 1:].T])
    world = np.einsum("nij,nj->ni", R, accel)
    knots = np.searchsorted(grid, t)
    rows = []
    for j in range(lag, len(t)-lag):
        i, k = j-lag, j+lag
        left, right = t[j]-t[i], t[k]-t[j]
        duration = .5*(left+right)
        sl = slice(knots[i], knots[k])
        alpha = np.minimum((mid[sl]-t[i])/left, (t[k]-mid[sl])/right)
        weights = alpha*(grid[1:][sl]-grid[:-1][sl])/duration

        def accel_diff(data):
            return ((data[k]-data[j])/right - (data[j]-data[i])/left)/duration

        rows.append((accel_diff(position), weights @ world[sl],
                     np.einsum("n,nij->ij", weights, R[sl]), accel_diff(rotation)))
    return tuple(map(np.asarray, zip(*rows)))


def solve(rows, nuisance=True):
    motion, inertial, mean_R, angular = rows
    n = len(motion)
    # Constant world gravity and optional constant body offset and lever arm.
    columns = [np.tile(np.eye(3), (n, 1))]
    if nuisance:
        columns.extend([mean_R.reshape(-1, 3), angular.reshape(-1, 3)])
    A = np.hstack(columns)
    xy = np.column_stack([motion.ravel(), inertial.ravel()])
    x, y = (xy - A @ np.linalg.lstsq(A, xy, rcond=None)[0]).T
    if min(x @ x, y @ y) < 1.e-12:
        raise ValueError("No identifiable linear excitation")
    slope = x @ y / (x @ x)
    coef = np.linalg.lstsq(A, xy[:, 1] - slope*xy[:, 0], rcond=None)[0]
    return dict(n=n, fitted=float(slope), gravity_norm=float(np.linalg.norm(coef[:3])),
                bias_norm=float(np.linalg.norm(coef[3:6])), lever_m=float(np.linalg.norm(coef[6:])),
                correlation=float(x @ y / np.sqrt((x @ x)*(y @ y))),
                rms_mps2={key: float(np.sqrt(np.mean((y - s*x)**2))) for key, s in
                          (("zero", 0.), ("work", .256), ("raw", 1.), ("fit", slope))})


def examine(root, name, download):
    t, p, q, imu, hashes = load(root, name, download)
    results = {}
    for lag in (1, 2, 4, 8):
        rows = inertial_pairs(t, p, q, imu, lag, 0.)
        main = solve(rows)
        main["gravity_only"] = solve(rows, False)
        main["half_fits"] = [solve([a[part] for a in rows])["fitted"]
                             for part in np.array_split(np.arange(len(rows[0])), 2)]
        main["offset_fits"] = [solve(inertial_pairs(t, p, q, imu, lag, delta))["fitted"]
                               for delta in (-.02, .02)]
        results[str(lag)] = main
    return dict(input_sha256=hashes, poses=len(t), seconds=float(t[-1]), sensor_rows=len(imu),
                by_lag=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    out = dict(scope="Full development trajectories and IMU. No RGB or depth input. Exploratory.",
               clips={k: examine(args.root, k, args.download) for k in INPUTS})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
