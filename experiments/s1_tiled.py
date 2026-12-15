"""Measure projection through readback on four fixed terminal SeedMap states."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from splatgain.tiled import Tiled

FIELDS = ("ids", "center", "orientation", "log_scale", "opacity_logit", "rgb")


def compare(a, b):
    if a.shape!=b.shape:
        raise AssertionError("size mismatch")
    err = np.abs(a-b)
    depth_diff = int(np.sum(err[...,5]>1.e-8))
    if not np.isfinite(err).all() or np.max(err[...,:5])>1.e-8 or depth_diff:
        raise AssertionError(f"output disagreement {np.max(err)}, {depth_diff} hard depths")
    return dict(rgb=float(err[...,:3].max()), moment=float(err[...,3].max()),
                opacity=float(err[...,4].max()), hard=float(err[...,5].max()), hard_diff=depth_diff)


def compare_grads(a,b):
    errors = {}
    for k,v in a.items():
        diff = np.abs(v-b[k])
        if not np.isfinite(diff).all() or np.max(diff)>1.e-6:
            raise AssertionError(f"gradient disagreement: {k} {np.max(diff)}")
        errors[k] = float(diff.max())
    return errors


def measure(backends, data, stride, vjp, rounds):
    K = data["K"].copy()
    K[:2,2] -= (stride-1)//2
    K[:2] /= stride
    h,w = 480//stride,640//stride
    field = {k:data[k] for k in FIELDS}
    upstream = data["upstream"] if vjp else None
    def run(device):
        return backends[device](field,K,data["T"],(h,w),upstream)
    # Warm up each backend and check every output pixel before timing.
    cpu, grad, c = run("cpu")
    gpu, gpu_grad, g = run("cuda")
    checks = dict(cpu_cuda=compare(cpu,gpu))
    if stride==16:
        for device,y in (("cpu",cpu),("cuda",gpu)):
            checks[device+"_dense"] = compare(y,data["dense"])
    if vjp:
        target = {k:data["grad_"+k] for k in grad}
        checks["grad_cpu_dense"] = compare_grads(grad,target)
        checks["grad_cuda_dense"] = compare_grads(gpu_grad,target)
    del gpu
    times = {k:[] for k in backends}
    for i in range(rounds):
        for key in (("cpu","cuda") if i%2==0 else ("cuda","cpu")):
            image, d, row = run(key)
            times[key].append(row)
            compare(cpu,image)
            if vjp:
                compare_grads(d,target)
            del image
    def summary(rows):
        val = {k:float(np.median([r[k] for r in rows])) for k in rows[0]}
        val["p95_total_ms"] = float(np.percentile([r["total_ms"] for r in rows],95))
        return val
    stats = {k:summary(v) for k,v in times.items()}
    print(h,w,vjp,[(k,round(v["total_ms"],3),round(v["raster_ms"],3)) for k,v in stats.items()],flush=True)
    return dict(shape_hw=[h,w], stride=stride, backward=vjp, checks=checks,
                warmup=dict(cpu=c,cuda=g), medians=stats, samples=times)


def status():
    props = "name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu"
    return subprocess.check_output(["nvidia-smi", "--query-gpu="+props, "--format=csv"],text=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--build-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--rounds",type=int,default=5)
    a = p.parse_args()
    if a.output.exists() or a.build_dir.exists() or a.rounds<1:
        p.error("choose fresh output, build directory and positive round count")
    metadata = dict(start=status(), numpy=str(np.__version__), rounds=a.rounds, build_load_ms={})
    backends = {}
    for key in ("cpu","cuda"):
        t = perf_counter_ns()
        backends[key] = Tiled(key,a.build_dir)
        metadata["build_load_ms"][key] = (perf_counter_ns()-t)/1.e6
    controls = json.loads((ROOT/"results/s1/footprint.json").read_text(encoding="utf8"))
    clips = {}
    for name, r in controls["clips"].items():
        with np.load(a.folder/(name+".npz"),allow_pickle=False) as f:
            data = dict(f)
        state = r["views"][-1]
        if (str(data["state"])!=state["state"] or str(data["query"])!=state["uid"]
                or len(data["ids"])!=state["points"]):
            raise AssertionError("unexpected map or camera")
        print(name, flush=True)
        runs = [measure(backends,data,s,b,a.rounds) for s,b in [(16,False),(16,True),(4,False),(1,False)]]
        clips[name] = dict(state=state["state"], points=state["points"], camera=state["uid"], runs=runs)
    metadata["end"] = status()
    report = dict(scope="Four fixed 40x30 SeedMap states, three output resolutions, FP64. No map updates.",
                  timing="End to end in process, synchronized, excluding input preparation, file IO and validation.",
                  memory="Explicit requested GPU bytes only. H2D includes gradient zeroing; raster includes sync.",
                  metadata=metadata, clips=clips)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(report,f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    main()
