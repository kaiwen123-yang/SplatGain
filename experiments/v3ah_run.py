"""Result-driven, finite D57 work queue. Start once in tmux. No wall-time cutoff.

The controller processes only its own children. A nonzero exit blocks the
dependent stage, independent jobs are completed, and all logs are retained.
"""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import time

ROOT = Path(os.environ["SG_RUN"])
LOG = ROOT/"queue"
MODULE = os.environ["RENDER"]
SCENES = ("1_desk", "1_desk2", "1_xyz", "1_room")
SEEDS = (11, 29, 47)
KIND = ("joint", "plain", "pool", "external")


def memory():
    free = int(subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True).splitlines()[0])
    used = {}
    for line in subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits"], text=True).splitlines():
        if line.strip():
            p, v = (col.strip() for col in line.split(","))
            if p.isdigit() and v.isdigit():
                used[int(p)] = int(v)
    return free, used


def worker(label, budget, module, *args):
    return label, budget, [sys.executable, "-Bu", MODULE, "experiments."+module, *map(str, args)]


def launch(jobs, cap):
    # Include process startup and still-unallocated portions of each individual
    # reservation. cuda.max_memory_allocated alone misses framework resources.
    pending, active, bad = list(jobs), {}, []
    LOG.mkdir(parents=True, exist_ok=True)
    while pending or active:
        for process in list(active):
            label, budget, stem = active[process]
            if process.poll() is None:
                continue
            code = process.returncode
            stem.with_suffix(".exit").write_text(str(code)+"\n")
            del active[process]
            if code:
                bad.append(label)
            print("exit", label, code, "waiting", len(pending), flush=True)
        if len(active) < cap and pending:
            free, used = memory()
            reserve = sum(max(0, limit-used.get(p.pid, 0)) for p, (_, limit, _) in active.items())
            free = free-reserve-3072
            idx = next((j for j, entry in enumerate(pending) if entry[1] <= free), None)
            if idx is not None:
                label, budget, command = pending.pop(idx)
                stem = LOG/(label+"_"+str(time.time_ns()))
                with stem.with_suffix(".log").open("xb") as out:
                    p = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
                active[p] = label, budget, stem
                print("start", label, p.pid, "available_mib", free, flush=True)
                continue
        if active or pending:
            time.sleep(3)
    if bad:
        raise RuntimeError("failed, inspect stage logs "+", ".join(bad))


def checked(name):
    path = ROOT/"results"/name
    if not path.is_file() or path.stat().st_size < 30:
        raise RuntimeError("incomplete receipt "+name)


def run(cap, private, start):
    steps = ("examples", "pilot", "fit", "build", "score", "audit")
    at = steps.index(start)
    if at == 0:
        launch([worker("board_"+s, 6300, "v3ah_examples", s)
                for s in ("2_xyz", "2_desk", "3_long_office_household")], min(3, cap))
    subprocess.run([sys.executable, "-B", "-m", "experiments.v3ah_examples", "audit"], check=True)
    checked("v3ah/examples.csv")
    if at <= 1:
        launch([worker("pilot", 6650, "v3ah_fit", "pilot")], 1)
    if at <= 2:
        work = []
        for seed in SEEDS:
            for kind in KIND:
                work.append(worker(f"fit_{kind}_{seed}", 7000, "v3ah_fit", kind, seed))
        if private:
            checked("v3ai/actions.csv")
            subprocess.run([sys.executable, "-B", "-m", "experiments.v3ai_corridor", "validate"], check=True)
            for i in range(3):
                work.insert(1+2*i, worker("corridor_"+str(i+1), 6200, "v3ai_score", i+1))
        launch(work, cap)
        if private:
            subprocess.run([sys.executable, "-B", "-m", "experiments.v3ai_score", "collect"], check=True)
            checked("v3ai/corridor.csv")
    subprocess.run([sys.executable, "-B", "-m", "experiments.v3ah_fit", "audit"], check=True)
    checked("v3ah/models.csv")
    if at <= 3:
        launch([worker("map_"+s, 15100, "v3ah_eval", "build", s) for s in SCENES], cap)
    subprocess.run([sys.executable, "-B", "-m", "experiments.v3ah_eval", "panel"], check=True)
    checked("v3ah/maps.csv")
    if at <= 4:
        launch([worker("read_"+s, 6850, "v3ah_eval", "score", s) for s in SCENES], cap)
    subprocess.run([sys.executable, "-B", "-m", "experiments.v3ah_eval", "collect"], check=True)
    checked("v3ah/pairs.csv")
    print("all requested stages validated", flush=True)


if __name__ == "__main__":
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", default=6, type=int, choices=range(1, 7))
    parser.add_argument("--from-stage", choices=("examples", "pilot", "fit", "build", "score", "audit"),
                        default="examples")
    parser.add_argument("--also-corridor", action="store_true")
    p = parser.parse_args()
    run(p.workers, p.also_corridor, p.from_stage)
