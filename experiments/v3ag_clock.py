"""Rebuild the selected analytic maps and the all-frame external baseline in paired runs.

The raw condition executes a new tracker for EACH map. No query data are read
until every process has exited and all write clocks are verified.
"""
import json
import os
from pathlib import Path
import resource
from statistics import mean, median
import subprocess as sp
import sys
from threading import Event, Thread
import time
from unittest.mock import patch

import psutil

from experiments import v3x_clock as clock
from experiments.v3ad_sensor import FAST, source_folder, DEV, read, publish, digest
from experiments.v3af_clock import EXTERNAL, PARAMS, prepare, ROOT

BIN = ROOT/"native/sgmap"
FRONT = FAST/"sgtrack"
RULES = {"extra_color": (3, 3, "6,1,12,1,1.65,2,3"),
         "coarse_color": (4, 3, "6,1,12,1,1.25,2,3")}
ORDER = ("extra_color", "go", "coarse_color")
TRACKS = {"fixed": clock.SMOOTH, "raw": FAST/"orb4"}
OUT = ROOT/"results/v3ag/clock"
STORE = ROOT/"coupled_clock"
KEYS = ("ok2_pct", "ok10_pct", "edge10_pct", "miss_pct", "mae_cm", "close_pct",
        "distant_pct", "psnr", "ssim", "lpips")


def execute(cmd, cwd, env, path, nv, gpu):
    end = Event()
    samples, failed = [], []

    def watch(proc):
        try:
            task = psutil.Process(proc.pid)
            while not end.is_set():
                contexts = nv.nvmlDeviceGetComputeRunningProcesses(gpu)
                own = sum(p.usedGpuMemory for p in contexts if p.pid == proc.pid)
                others = [p.usedGpuMemory for p in contexts if p.pid != proc.pid]
                try:
                    rss = task.memory_info().rss
                except psutil.NoSuchProcess:
                    rss = 0
                samples.append((own, len(others), sum(others), rss))
                end.wait(.01)
        except Exception as exc:
            failed.append(exc)

    with path.open("xb") as log:
        t = time.perf_counter()
        proc = sp.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=sp.STDOUT)
        meter = Thread(target=watch, args=(proc,))
        meter.start()
        code = proc.wait()
        done = time.perf_counter()
        end.set()
        meter.join()
    if failed or code or not samples:
        raise RuntimeError((code, failed, path.name))
    return t, done, samples


def trial(mode, s, a, rep, rank, nv, gpu):
    origin = TRACKS[mode]
    src = origin/"external"/s
    raw = mode == "raw"
    ref, = read(src/"verified.csv")
    original = src/"mav0"
    folder = STORE/mode/f"r{rep}"/s/a
    sig = dict(mode=mode, scene=s, arm=a, rep=rep, order=rank,
               mapper=digest(BIN) if a != "go" else clock.BINARY,
               tracker=digest(FRONT) if raw else "", params=PARAMS if a == "go" else str(RULES[a]))
    dest = folder/"done.json"
    if dest.exists():
        q = json.loads(dest.read_text())
        assert all(q[k] == v for k, v in sig.items())
        assert q["log"] == digest(folder/"stdout.log") and q["track"] == ref["track"]
        return q
    folder.mkdir(parents=True, exist_ok=True)
    incoming = folder/"tracker"/"mav0" if raw else original
    if a == "go":
        with patch.object(clock, "SMOOTH", EXTERNAL):
            cmd, cwd, env = clock.command(s, "go", folder)
        cmd[-2] = incoming
    else:
        h, steps, params, *extra = RULES[a]
        cmd = [BIN, "--input", incoming, "--out", folder/"field.sg16", "--stride", str(h),
               "--steps", str(steps), "--visibility", params]
        if extra:
            assert len(extra) == 1
            cmd.extend(["--consensus", extra[0]])
        cwd, env = folder, os.environ.copy()
    if raw:
        old, = read(src/"chain.csv")
        assert old["tracker"] == sig["tracker"] and old["track"] == ref["track"]
        track = [FRONT, "--input", source_folder(s, 4), "--out", incoming.parent, "--stride", "4",
                 "--method", "orb", "--features", "512", "--threads", "12"]
        front_env = dict(os.environ, OMP_NUM_THREADS="12", OMP_WAIT_POLICY="PASSIVE")
    usage0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    start, front_s, meter = None, 0., []
    if raw:
        start, end, meter = execute(track, folder, front_env, folder/"front.log", nv, gpu)
        front_s = end-start
        # Both paths get identical prepared inputs. Directory setup counts in the chain.
        for key in ("cam0", "cam1"):
            (incoming/key).symlink_to("rgb0", target_is_directory=True)
    mid, stop, watch = execute(cmd, cwd, env, folder/"stdout.log", nv, gpu)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    elapsed = stop-(start if raw else mid)
    if raw:
        info = json.loads((folder/"front.log").read_text())
        assert info["writes"] == info["scheduled"] == int(old["writes"])
        assert digest(incoming.parent/"registration.csv") == old["raw_path_sha"]
        for item in ("gt_trajectory.csv", "rgb0/data.csv", "depth0/data.csv"):
            assert digest(incoming/item) == digest(original/item)
        from experiments.v3ad_baseline import files
        observations, identity = files(incoming)
        assert len(observations) == info["writes"] and identity == old["sensor"] == ref["sensor"]
    if a == "go":
        assert "SG8 DROP" not in (folder/"stdout.log").read_text(errors="replace")
        with patch.object(clock, "SMOOTH", origin):
            built = clock.external(s, folder)
        r, = read(folder/"verified.csv")
        assert int(r["keyframes"]) == built["writes"]
    else:
        built = json.loads((folder/"stdout.log").read_text())
        assert built["visibility_steps"] == 6 and built["steps"] == steps and built["stride"] == h
        if extra:
            count, gate, strength = map(float, extra[0].split(","))
            assert (built["consensus_steps"], built["consensus_mode"]) == (count, gate)
            assert abs(built["consensus_weight"] - strength) < 1.e-6
        assert built["camera_csv"] == digest(incoming/"gt_trajectory.csv")
        assert built["map_id"] == digest(folder/"field.sg16")
    assert int(ref["writes"]) == built["writes"] and ref["sensor"] == built["sensor"]
    memory, contexts, other, rss = zip(*(meter+watch))
    assert max(memory) < 2**40 and max(other) < 2**40
    row = dict(**sig, **{k: built[k] for k in ("map_id", "sensor", "writes", "points", "output_bytes")},
               camera=digest(incoming/"gt_trajectory.csv"), track=ref["track"], log=digest(folder/"stdout.log"),
               process_s=elapsed, track_s=front_s, map_s=stop-mid, cpu_s=usage.ru_utime+usage.ru_stime-
               usage0.ru_utime-usage0.ru_stime, peak_mib=max(memory)/2**20, rss_bytes=max(rss),
               other_peak_mib=max(other)/2**20, concurrent=int(max(contexts)>0), samples=len(memory))
    temp = dest.with_suffix(".part")
    temp.write_text(json.dumps(row, allow_nan=False))
    temp.replace(dest)
    print(mode, s, a, rep, *[round(row[k], 4) for k in ("track_s","map_s","process_s","other_peak_mib")],
          flush=True)
    return row


def run(mode):
    import pynvml as nv
    prepare()
    OUT.mkdir(exist_ok=True, parents=True)
    nv.nvmlInit()
    rows = []
    try:
        gpu = nv.nvmlDeviceGetHandleByIndex(0)
        for rep in range(3):
            for j in range(4):
                s = DEV[(j+rep) % 4]
                order = ORDER if rep % 2 == 0 else ORDER[::-1]
                k = (j+rep) % len(ORDER)
                for a in order[k:] + order[:k]:
                    rows.append(trial(mode, s, a, rep, len(rows), nv, gpu))
        assert len(rows) == len(DEV)*3*len(ORDER)
        publish(OUT, mode+"_times", rows)
    finally:
        nv.nvmlShutdown()


def check(mode):
    import cv2
    import torch
    from experiments.v3x_export import readout, metric
    from experiments.v3l_score import evaluate, query_list
    from experiments.eth_audit import compare
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    origin = TRACKS[mode]
    os.chdir(origin)
    query_list.cache_clear()
    model, results, poses = metric(), [], []
    rows = read(OUT/(mode+"_times.csv"))
    assert len(rows) == len(DEV)*3*len(ORDER)
    for r in rows:
        a, s = r["arm"], r["scene"]
        folder = STORE/mode/("r"+r["rep"])/s/a
        assert r["camera"] == digest(origin/f"external/{s}/mav0/gt_trajectory.csv")
        assert r["log"] == digest(folder/"stdout.log")
        if a == "go":
            audit = compare(origin/f"external/{s}/mav0/gt_trajectory.csv", folder/"goRun/gt_trajectory.csv-gs.csv")
            assert audit["rows"] == int(r["writes"]) and max(audit["max_m"], audit["max_rad"]) < 1.e-6
            poses.append(dict(scene=s, rep=r["rep"], **audit))
            field, = list((folder/"goRun/gs/merged").glob("*/point_cloud.ply"))
            assert digest(field) == r["map_id"]
            if not (folder/"summary.csv").exists():
                evaluate(s, "go", 0, folder, folder, model, save_views=False)
            path = folder/"per_view.csv"
        else:
            assert digest(folder/"field.sg16") == r["map_id"]
            if not (folder/"summary.csv").exists():
                publish(folder, "summary", [dict(map_sha=r["map_id"], **readout(s, folder, model))])
            path = folder/"views.csv"
        summary, = read(folder/"summary.csv")
        assert summary["map_sha"] == r["map_id"]
        results.append(dict(**r, views=summary["views"], valid=summary["valid"],
                            table=digest(path), **{k: float(summary[k]) for k in KEYS}))
    assert len(poses) == 12
    publish(OUT, mode+"_poses", poses)
    publish(OUT, mode+"_scores", results)
    return summarize(mode, results)


def summarize(mode, results):
    by_scene, macro = [], []
    for s in DEV:
        g = [r for r in results if r["scene"] == s]
        assert len(g) == 3*len(ORDER) == len({(x["arm"], x["rep"]) for x in g})
        assert all(len({r[k] for r in g}) == 1 for k in ("valid", "views", "sensor", "camera", "track", "writes"))
        for a in ORDER:
            z = [r for r in g if r["arm"] == a]
            one = dict(scene=s, arm=a, writes=z[0]["writes"], views=z[0]["views"],
                       shared=sum(int(r["concurrent"]) for r in z),
                       peak_mib=max(float(r["peak_mib"]) for r in z),
                       rss_bytes=max(int(r["rss_bytes"]) for r in z))
            one.update({k: median(float(r[k]) for r in z)
                        for k in ("map_s","track_s","process_s","cpu_s","output_bytes")})
            one.update({k: mean(float(r[k]) for r in z) for k in KEYS})
            by_scene.append(one)
    for a in ORDER:
        q = [r for r in by_scene if r["arm"] == a]
        summary = dict(arm=a, peak_mib=max(r["peak_mib"] for r in q),
                       rss_bytes=max(r["rss_bytes"] for r in q))
        summary.update({k: sum(float(r[k]) for r in q)
                        for k in ("shared","writes","views","map_s","track_s","process_s","cpu_s")})
        summary.update({k: mean(float(r[k]) for r in q) for k in (*KEYS, "output_bytes")})
        assert summary["writes"] == (418 if mode == "raw" else 399) and summary["views"] == 81
        macro.append(summary)
    go, = [r for r in macro if r["arm"] == "go"]
    for r in macro:
        r["ratio"] = go["process_s"]/r["process_s"]
        r["joint_quality"] = int(ahead(r, go))
        r["quality_10x"] = int(ahead(r, go) and r["ratio"] >= 10.)
    publish(OUT, mode+"_scene", by_scene)
    publish(OUT, mode+"_summary", macro)
    print("verified", mode, [(r["arm"], r["ratio"], r["quality_10x"]) for r in macro], flush=True)


def ahead(a, b):
    return (all(a[k] > b[k] for k in ("ok10_pct", "ok2_pct", "edge10_pct", "psnr", "ssim")) and
            all(a[k] < b[k] for k in ("miss_pct", "mae_cm", "lpips")))


if __name__ == "__main__":
    assert __debug__ and sys.argv[2] in TRACKS
    {"run": run, "score": check}[sys.argv[1]](sys.argv[2])
