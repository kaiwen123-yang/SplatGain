"""Cold processes on the 399-write TUM split, including the retained-frame external control.

The v3ab loop and exit-to-exit semantics are unchanged. The external application
uses the validated 'retain' config and the very same mav0 tree as our mapper.
"""
import json
import os
from pathlib import Path
import resource
from statistics import median
import sys
from unittest.mock import patch

from experiments import v3ab_cost as cost, v3x_clock as clock

ROOT = Path(os.environ["SG_RUN"]).resolve()
OUT = ROOT / "results/v3af"
EXTERNAL = clock.BASE / "gopanel/retain"
DEST = ROOT / "retain"
ARMS = ("native4once", "go", "native4", "native3", "native5")
PARAMS = "8a0d03366b2f4635764a855e74258a1cfdac1ae6e9bdccbb9a2be1427aa5b074"
CONFIG = "optimization_params_tum_rgbd_gs.json"
request = cost.request


def prepare():
    import hashlib
    import cv2
    takes = 0
    for scene in clock.SCENES:
        p = clock.SMOOTH / "external" / scene
        h, = clock.read(p/"verified.csv")
        w = EXTERNAL / "external" / scene
        assert (p/"mav0").samefile(w/"mav0")
        assert clock.digest(w/"config"/CONFIG) == PARAMS
        assert json.loads((w/"config"/CONFIG).read_text()) == dict(
            json.loads((p/"config"/CONFIG).read_text()), keep_all_frames=True)
        for key, name in (("config", "okvis2.yaml"), ("mapping", "se2.yaml")):
            assert clock.digest(w/"config"/name) == h[key]
        data = clock.read(p/"mav0/rgb0/data.csv")
        assert data == clock.read(p/"mav0/depth0/data.csv") and len(data) == int(h["writes"])
        check = hashlib.sha256()
        for r in data:
            rgb = cv2.imread(str(p/"mav0/rgb0/data"/r["filename"]), 1)
            z = cv2.imread(str(p/"mav0/depth0/data"/r["filename"]), -1)
            assert rgb.shape == (120, 160, 3) and z.shape == (120, 160) and z.dtype == "uint16"
            check.update(rgb[:, :, ::-1].tobytes() + z.astype("<u2").tobytes())
        assert check.hexdigest() == h["sensor"]
        assert h["track"] == clock.digest(clock.SMOOTH/f"tracks/{scene}.csv")
        takes += len(data)
    assert takes == 399
    OUT.mkdir(exist_ok=True, parents=True)


def retained(scene, arm, folder):
    if arm == "go":
        with patch.object(clock, "SMOOTH", EXTERNAL):
            return clock.command(scene, "go", folder)
    return request(scene, arm, folder)


def measure():
    import pynvml as nv
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    nv.nvmlInit()
    rows = []
    try:
        gpu = nv.nvmlDeviceGetHandleByIndex(0)
        with patch.multiple(cost, request=retained, DEST=DEST):
            for rep in range(3):
                for j in range(4):
                    s = clock.SCENES[(j + rep) % 4]
                    names = ARMS[::-1] if rep % 2 else ARMS
                    k = (j + 2 * rep) % len(names)
                    for a in names[k:] + names[:k]:
                        v = cost.measure(s, a, rep, len(rows), nv, gpu)
                        log = DEST / f"r{rep}" / s / a / "stdout.log"
                        assert log.is_file() and "SG8 DROP" not in log.read_text(errors="ignore")
                        rows.append(dict(**v, control_params=PARAMS if a == "go" else "",
                                         log=clock.digest(log)))
        assert len(rows) == 60
        clock.publish(OUT, "retained", rows)
    finally:
        nv.nvmlShutdown()


def score():
    import torch
    import cv2
    from experiments import v3x_clock_verify as verify
    from experiments.eth_audit import compare
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.09)
    rows = clock.read(OUT / "retained.csv")
    assert len(rows) == 60 and sum(int(r["writes"]) for r in rows) == 399 * 3 * 5
    checks = []
    for i, r in enumerate(rows):
        a, s, rep = r["arm"], r["scene"], r["round"]
        d = DEST / ("r" + rep) / s / a
        assert i == int(r["order"]) and r["log"] == clock.digest(d/"stdout.log")
        if a == "go":
            z = compare(clock.SMOOTH/f"external/{s}/mav0/gt_trajectory.csv",
                        d/"goRun/gt_trajectory.csv-gs.csv")
            assert z["rows"] == int(r["writes"]) and max(z["max_m"], z["max_rad"]) < 1.e-6
            record, = clock.read(next((d/"goRun").glob("*run_summary.csv")))
            checks.append(dict(scene=s, repetition=rep, keyframes=record["keyframes"], **z))
    assert len(checks) == 12
    clock.publish(OUT, "retained_poses", checks)
    with patch.multiple(verify, ARMS=ARMS, BENCH=DEST, PUB=OUT):
        verify.collect()
    group = []
    for a in ARMS:
        arm = [r for r in rows if r["arm"] == a]
        group.append(dict(arm=a,
                          cpu_s=sum(median(float(r["cpu_s"]) for r in arm if r["scene"] == s)
                                    for s in clock.SCENES),
                          max_rss_bytes=max(int(r["rss_sampled_bytes"]) for r in arm),
                          active_samples=min(int(r["gpu_samples"]) for r in arm)))
    clock.publish(OUT, "retained_cpu", group)


if __name__ == "__main__":
    assert __debug__
    prepare()
    {"measure": measure, "score": score}[sys.argv[1]]()
