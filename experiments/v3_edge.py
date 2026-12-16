"""Opt-in synthetic dense encoder inference, batch 1, pre-LN, ReLU, FFN 4d.

Measure host wall time for one forward from resident input to resident output,
synchronizing CUDA before and after. No mapping, transfers, energy, TensorRT or
training. GPU peaks include the model and warmup, not all board allocations.
CPU smoke uses a tiny NumPy reference solely to exercise the timing/CSV path.
"""
import argparse
import csv
import math
import multiprocessing as mp
from pathlib import Path
from time import perf_counter_ns


def percentile(values, fraction):
    x = sorted(values)
    pos = fraction*(len(x)-1)
    i = math.floor(pos)
    return x[i]+(pos-i)*(x[math.ceil(pos)]-x[i])


def measure(row, forward, synchronize, finite):
    """Warmup includes the first forward. Validate outputs outside timed calls."""
    def run():
        synchronize()
        t = perf_counter_ns()
        output = forward()
        synchronize()
        ms = (perf_counter_ns()-t)/1e6
        if not finite(output):
            raise ValueError("nonfinite output")
        return ms

    row["first_ms"] = run()
    for _ in range(row["warmup"]-1):
        run()
    times = []
    for _ in range(row["repeats"]):
        times.append(run())
        row["completed"] += 1
    row.update(p50_ms=percentile(times, .50), p95_ms=percentile(times, .95),
               p99_ms=percentile(times, .99))


def smoke(row):
    import numpy as np
    rng = np.random.default_rng(703)
    n, d, h = row["tokens"], row["width"], row["heads"]
    def matrix(i, j):
        return rng.standard_normal((i, j), dtype=np.float32)/math.sqrt(i)
    x = matrix(n, d)
    qkv, proj, up, down = matrix(d, 3*d), matrix(d, d), matrix(d, 4*d), matrix(4*d, d)
    def norm(a):
        return (a-a.mean(-1, keepdims=True))/np.sqrt(a.var(-1, keepdims=True)+1e-5)
    def forward():
        q, k, v = (norm(x) @ qkv).reshape(n, 3, h, d//h).transpose(1, 2, 0, 3)
        logits = q @ k.transpose(0, 2, 1)/math.sqrt(d//h)
        weights = np.exp(logits-logits.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        y = x+(weights @ v).transpose(1, 0, 2).reshape(n, d) @ proj
        return y+np.maximum(norm(y) @ up, 0) @ down
    row.update(version=np.__version__, device="CPU", parameters=12*d*d)
    measure(row, forward, lambda: None, lambda y: np.isfinite(y).all())


def cuda(row):
    import torch
    row.update(version=str(torch.__version__), cuda_version=torch.version.cuda or "")
    if not torch.cuda.is_available():
        row["status"] = "no_cuda"
        return
    torch.manual_seed(703)
    row["device"] = torch.cuda.get_device_name()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    try:
        d = row["width"]
        dtype = {"float16": torch.float16, "float32": torch.float32}[row["dtype"]]
        with torch.inference_mode():
            model = torch.nn.Sequential(*(torch.nn.TransformerEncoderLayer(
                d, row["heads"], dim_feedforward=4*d, dropout=0., activation="relu",
                norm_first=True, batch_first=True, device="cuda", dtype=dtype)
                for _ in range(row["layers"]))).eval()
            row["parameters"] = sum(p.numel() for p in model.parameters())
            x = torch.randn((1, row["tokens"], d), device="cuda", dtype=dtype)
            measure(row, lambda: model(x), torch.cuda.synchronize,
                    lambda y: y.shape == x.shape and torch.isfinite(y).all().item())
    finally:
        row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved())


def config(layers, tokens, cpu, warmup, repeats):
    d = 32 if cpu else 768
    return dict(backend="numpy_smoke" if cpu else "torch_encoder", version="", cuda_version="",
                device="", dtype="float32" if cpu else "float16", batch=1, layers=layers,
                tokens=tokens, width=d, heads=4 if cpu else 12, parameters="",
                matmul_flops=layers*(24*tokens*d*d + 4*tokens*tokens*d),
                warmup=warmup, repeats=repeats, completed=0, first_ms="", p50_ms="", p95_ms="", p99_ms="",
                peak_allocated_bytes="", peak_reserved_bytes="", status="pending", error="")


def execute(row, fn):
    try:
        fn(row)
        if row["status"] == "pending":
            row["status"] = "ok"
    except Exception as e:
        oom = isinstance(e, MemoryError) or type(e).__name__ == "OutOfMemoryError"
        oom |= "out of memory" in str(e).lower()
        row.update(status="oom" if oom else "missing_dependency" if isinstance(e, ImportError)
                   else "failed", error=type(e).__name__, p50_ms="", p95_ms="", p99_ms="")
    return row


def worker(row, pipe):
    with pipe:
        pipe.send(execute(row, cuda))


def isolated(row):
    # Avoid carrying allocator state across shapes. A killed worker is not proof of OOM.
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(row, writer))
    process.start()
    writer.close()
    with reader:
        try:
            result = reader.recv()
        except EOFError:
            result = None
    process.join()
    if process.exitcode or not result:
        row.update(status="failed", error=f"worker_exit_{process.exitcode}")
        return row
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-cuda", action="store_true")
    mode.add_argument("--cpu-smoke", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--tokens", nargs="+", type=int, choices=(1024, 2048, 4096, 8192),
                   default=[1024, 4096])
    p.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    a = p.parse_args(argv)
    if min(a.warmup, a.repeats) < 1:
        p.error("warmup and repeats must be positive")
    shapes = [(1, 16)] if a.cpu_smoke else [(l, n) for l in (6, 12, 24) for n in a.tokens]
    a.output.parent.mkdir(exist_ok=True, parents=True)
    failed = False
    with a.output.open("x", encoding="utf8", newline="") as stream:
        for i, (layers, tokens) in enumerate(shapes):
            row = config(layers, tokens, a.cpu_smoke, a.warmup, a.repeats)
            if a.run_cuda:
                row["dtype"] = a.dtype
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            result = execute(row, smoke) if a.cpu_smoke else isolated(row)
            writer.writerow(result)
            stream.flush()
            print(layers, tokens, result["status"], flush=True)
            failed |= result["status"] != "ok"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
