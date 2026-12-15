"""Linux CPU paired audit. No query rendering, snapshots or scoring.

Example after prebuilding the shared CPU renderer:
python3 experiments/b2_timing.py --root work/real --models results/b2/models \
    --output work/cost.json --pairs 6 --variant interaction

Each observation is a fresh interpreter. The parent measures launch through
exit with perf_counter and wait4. The confidence bounds concern repeated runs
on this host, conditional on the scene and the chosen policy weights.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from statistics import fmean, median, stdev
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
GATES = ("wall_s", "cpu_s", "p95_ms", "peak_rss_kib")
AUX = ("service_s", "update_s", "update_p95_ms")
THREAD_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
MARKER = "SPLATGAIN_AUDIT="


def _t95(df):
    """One-sided Student t 95th percentile via x=sqrt(df)*tan(theta)."""
    if df < 1:
        raise ValueError("Need a positive number of degrees of freedom")

    def integral(theta):
        # Integral of cos(theta) ** (df-1), from zero.
        sine, cosine = math.sin(theta), math.cos(theta)
        a, b = theta, sine
        for k in range(2, df):
            a, b = b, ((k - 1) * a + sine * cosine ** (k - 1)) / k
        return a if df == 1 else b

    lo, hi = 0.0, math.pi / 2
    target = 0.90 * integral(hi)
    for _ in range(55):
        mid = (lo + hi) / 2
        if integral(mid) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(df) * math.tan((lo + hi) / 2)


def _median_upper(values):
    """Exact distribution-free one-sided order bound, assuming iid pairs."""
    n = len(values)
    mass = 0
    for k, value in enumerate(sorted(values), 1):
        mass += math.comb(n, k - 1)
        if 20 * mass >= 19 * (1 << n):
            return value, mass / (1 << n)
    return None, None


def _p95(values):
    """Nearest rank, retaining the first frame."""
    if not values:
        raise ValueError("No frame observations")
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def summarize(pairs, key):
    """B/A ratios. A paired run is one observation, regardless of frame count."""
    a = [p["A"][key] for p in pairs]
    b = [p["B"][key] for p in pairs]
    if len(a) < 2 or any(v <= 0 or not math.isfinite(v) for v in a + b):
        raise ValueError(f"Expected at least two positive finite pairs for {key}")
    ratios = [y / x for x, y in zip(a, b)]
    logs = [math.log(x) for x in ratios]
    mean, sd = fmean(logs), stdev(logs)
    hi = math.exp(mean + _t95(len(a) - 1) * sd / math.sqrt(len(a)))
    sign_hi, confidence = _median_upper(ratios)
    order = {}
    for name in ("AB", "BA"):
        group = [x for x, pair in zip(logs, pairs) if pair["order"] == name]
        order[name] = math.exp(fmean(group)) if group else None
    return dict(a_mean=fmean(a), b_mean=fmean(b), a_cv=stdev(a)/fmean(a), b_cv=stdev(b)/fmean(b),
                ratios=ratios, ratio_of_totals=math.fsum(b)/math.fsum(a),
                ratio_geomean=math.exp(mean), log_ratio_sd=sd,
                ratio_median=median(ratios), by_order_geomean=order,
                u95_geomean_t=hi, u95_median_sign=sign_hi, sign_confidence=confidence,
                nonincrease_both=(hi <= 1 and sign_hi <= 1) if sign_hi is not None else None)


def _worker(root, models, scene, variant, stream=False):
    # Dependencies, sequence validation and policy/model loading all happen in the child.
    start = perf_counter()
    sys.path.insert(0, str(ROOT / "src"))
    if stream:
        from splatgain.b2.png import StreamSequence as Sequence
    else:
        from splatgain.real.sequence import Sequence
        import PIL.Image  # include original B1 eager import outside per-frame latency
    if variant.startswith("b3_"):
        import splatgain.b3.policy as p
    else:
        import splatgain.b2.policy as p

    imported = perf_counter()
    seq = Sequence(root / scene / "sequence.json", 4)
    manifest = perf_counter()
    policy = p.Policy(variant, models, scene)
    from splatgain.real.mapping import State
    state = State.empty()
    ready = perf_counter()
    updates, reads = [], []
    inputs = sha256()
    for rec in seq.maps:
        tic = perf_counter()
        frame = seq._read(rec, False)
        loaded = perf_counter()
        state = policy.update(state, frame)
        done = perf_counter()
        reads.append((loaded - tic) * 1000)
        updates.append((done - loaded) * 1000)
        # Excluded from frame latency. Included in the measured whole process.
        inputs.update(frame.fingerprint.encode("ascii"))
    mapped = perf_counter()
    final = state.fingerprint
    end = perf_counter()
    latencies = [a + b for a, b in zip(reads, updates)]
    return dict(variant=variant, stream=stream, sequence_sha256=seq.sha, input_sha256=inputs.hexdigest(),
                map_ids=[str(x["id"]) for x in seq.maps],
                query_ids=[str(x["id"]) for x in seq.queries],
                points=len(state.points), final_sha256=final, service_s=end-start,
                imports_s=imported-start, manifest_s=manifest-imported,
                policy_init_s=ready-manifest, final_digest_s=end-mapped,
                input_s=math.fsum(reads)/1000, update_s=math.fsum(updates)/1000,
                read_ms=reads, update_ms=updates, p95_ms=_p95(latencies),
                update_p95_ms=_p95(updates), first_frame_ms=latencies[0])


def _child_env():
    return {**os.environ, **{k: "1" for k in THREAD_KEYS}, "CUDA_VISIBLE_DEVICES": "",
            "OMP_DYNAMIC": "FALSE", "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}


def _run(command, env):
    """Measure the entire child, including interpreter teardown and OS high-water RSS."""
    start = perf_counter()
    with subprocess.Popen(command, stdout=subprocess.PIPE, env=env) as proc:
        data = proc.stdout.read()
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        wall = perf_counter() - start
    if proc.returncode:
        raise RuntimeError(f"Timing worker failed with code {proc.returncode}")
    lines = [s[len(MARKER):] for s in data.decode("utf-8").splitlines() if s.startswith(MARKER)]
    if len(lines) != 1:
        raise RuntimeError("Expected one worker receipt")
    return dict(json.loads(lines[0]), wall_s=wall, cpu_s=usage.ru_utime + usage.ru_stime,
                user_s=usage.ru_utime, system_s=usage.ru_stime, peak_rss_kib=usage.ru_maxrss,
                voluntary_switches=usage.ru_nvcsw, involuntary_switches=usage.ru_nivcsw)


def _check(pairs):
    first = pairs[0]["A"]
    for pair in pairs:
        for alias in "AB":
            row = pair[alias]
            for key in ("sequence_sha256", "input_sha256", "map_ids", "query_ids"):
                if row[key] != first[key]:
                    raise ValueError(f"Unpaired scene inputs or frame order: {key}")
            for key in ("variant", "points", "final_sha256"):
                if row[key] != pairs[0][alias][key]:
                    raise ValueError(f"Nonrepeatable {alias} map: {key}")
            if not row["map_ids"] or len(row["map_ids"]) != len(row["update_ms"]):
                raise ValueError("Incomplete map updates")
            if len(row["map_ids"]) != len(row["read_ms"]):
                raise ValueError("Incomplete frame reads")


def audit_scene(args, scene):
    pairs = []
    for idx in range(args.pairs):
        order = "AB" if idx % 2 == 0 else "BA"
        pair = {"order": order}
        for alias in order:
            variant = args.baseline if alias == "A" else args.variant
            stream = getattr(args, "stream", "none") in ("both", alias)
            pair[alias] = _run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", scene, variant,
                 "--root", str(args.root), "--models", str(args.models),
                 "--stream", "both" if stream else "none"], _child_env())
        pairs.append(pair)
        _check(pairs)
        print(f"{scene} {idx+1}/{args.pairs} {order}  "
              f"A={pair['A']['wall_s']:.4f}s B={pair['B']['wall_s']:.4f}s", flush=True)
    metrics = {k: summarize(pairs, k) for k in GATES + AUX}
    return dict(pairs=pairs, order_counts=dict(Counter(p["order"] for p in pairs)),
                metrics=metrics, all_four_nonincrease=all(
                    metrics[k]["nonincrease_both"] is True for k in GATES))

_PROTOCOL = {
    "A": "baseline",
    "B": "variant",
    "pairing": "Fresh serial CPU processes. AB then BA alternately. No warm-up runs or exclusions.",
    "wall_s": "Launch through child exit. Includes process startup, imports, model load, reads, "
              "all updates, input and final map digests, small receipt and teardown.",
    "cpu_s": "Linux wait4 child user + system CPU seconds, including startup and teardown.",
    "p95_ms": "Within each run, nearest-rank p95 of sequential frame decode + update. Includes "
              "the first map frame. Startup, input audit hashes and shutdown enter total costs only.",
    "peak_rss_kib": "Linux wait4 ru_maxrss, fresh interpreter process high-water mark.",
    "service_s": "After standard-library bootstrap to final map digest, including backend imports.",
    "update_s": "Sum of policy.update, including candidates, decision, additions and optimization.",
    "query_cost": "Query ID order checked. No query decoding, rendering for evaluation or scoring.",
    "exclusions": "Common renderer built beforehand. No state archive, offline policy training, "
                  "pose estimation, scoring or GPU. Includes online map optimization.",
    "uncertainty": "B/A per paired run. One-sided 95% Student bound on mean log ratio, exponentiated. "
                   "Also report a distribution-free order bound on median B/A when available. "
                   "Both assume independent exchangeable pairs; Student additionally assumes normal "
                   "log ratios. Diagnostics are marginal and conditional on one host and one scene.",
    "noise": "Sample CV per variant, paired log-ratio SD, AB and BA geometric means. "
             "OS caches are not flushed. Few pairs, scheduling and order effects limit inference.",
    "gate": "Each of wall_s, cpu_s, p95_ms and peak_rss_kib must satisfy both upper bounds <= 1. "
            "Insufficient samples cannot pass. No claim about total robot compute or GPU resources.",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/real"))
    parser.add_argument("--models", type=Path, default=Path("results/b2/models"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--baseline", choices=("b1", "fast_b1", "tiled_b1", "top36_fill"), default="b1")
    parser.add_argument("--variant", default="interaction")
    parser.add_argument("--scenes", nargs="+", choices=("bonn", "vista", "vista_new", "vista_b3"), default=["bonn", "vista"])
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--stream", choices=("none", "B", "both"), default="none")
    args = parser.parse_args(argv)
    if not sys.platform.startswith("linux"):
        parser.error("Linux or WSL is required for wait4 and RSS units")
    if args.worker:
        result = _worker(args.root, args.models, *args.worker, stream=args.stream == "both")
        print(MARKER + json.dumps(result, allow_nan=False, separators=(",", ":")))
        return
    if args.output is None or args.output.exists():
        parser.error("Specify a fresh --output file")
    if args.pairs < 2 or len(set(args.scenes)) != len(args.scenes):
        parser.error("Use >=2 pairs and distinct scenes")
    source = ROOT / "src/splatgain/real/raster.cu"
    key = sha256(source.read_bytes()).hexdigest()[:16]
    renderer = Path("work/build") / f"raster_cpu_{key}.so"
    if not renderer.is_file():
        parser.error("Build the shared CPU renderer before measuring either arm")
    if args.stream != "none":
        sys.path.insert(0, str(ROOT/"src"))
        from splatgain.b2.png import compile_decoder
        compile_decoder()
    report = dict(format="splatgain-b2-timing-v1", protocol=_PROTOCOL, stream=args.stream,
                  baseline=args.baseline, variant=args.variant, pairs=args.pairs,
                  device="cpu", thread_env={k: 1 for k in THREAD_KEYS},
                  python=platform.python_version(), machine=platform.machine(),
                  cpus_available=len(os.sched_getaffinity(0)),
                  renderer_sha256=sha256(renderer.read_bytes()).hexdigest(),
                  scoring_s=None, archive_s=None, offline_training_s=None,
                  scenes={name: audit_scene(args, name) for name in args.scenes})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, allow_nan=False, indent=2) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    for name, result in report["scenes"].items():
        print(name, {k: round(result["metrics"][k]["u95_geomean_t"], 5) for k in GATES})


if __name__ == "__main__":
    main()
