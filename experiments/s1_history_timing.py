"""Compute time for one candidate with three views, without I/O or training."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import torch
from s1_history import evidence, make, fit


@torch.no_grad()
def benchmark(models):
    data, _ = make(2408, 256)
    inputs = [{k:v[i:i+1] for k,v in data.items()} for i in range(256)]
    prepared = [evidence(o) for o in inputs]
    def run(name, i):
        if name == "features":
            return evidence(inputs[i])
        x, d = evidence(inputs[i]) if name.endswith("_full") else prepared[i]
        key = name.split("_")[0]
        return (d[..., 2].sum(1) if key=="profile" else models[key](x)) > 0
    times = {k:[] for k in ("features", "profile", "mlp", "attention",
                           "profile_full", "mlp_full", "attention_full")}
    for i in range(-16, 256):
        for key in list(times)[::1 if i%2 else -1]:
            start = perf_counter_ns()
            run(key, i)
            elapsed = perf_counter_ns()-start
            if i>=0:
                times[key].append(elapsed/1000)
    return dict(units="us, 1 CPU thread, one candidate, alternating order, warmup 16, 256 calls",
                torch=str(torch.__version__),
                feature_bytes=prepared[0][0].numel()*prepared[0][0].element_size(),
                raw_history_bytes=inputs[0]["pixels"].numel()*inputs[0]["pixels"].element_size(),
                time={k:dict(p50=median(v), p95=sorted(v)[243]) for k,v in times.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, y = make(2407, 512)
    f, _ = evidence(data)
    report = benchmark({k: fit(f,y,11,k=="attention") for k in ("mlp","attention")})
    print(report)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8", newline="") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
