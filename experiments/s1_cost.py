"""Balanced single-thread cost of integration only. Never loads a scoring image."""
import argparse
import json
import os
import platform
from pathlib import Path
import time

import numpy as np
from s1_hires_input import CLIPS, ROOT, SeedMap, Sequence, prepare, torch
from s1_lattice import Lattice

ARMS = dict(A=lambda:SeedMap(), B=lambda:SeedMap(max_additions=3072),
            C=lambda:Lattice(4,3072,False))
ORDERS = ("ABC","CBA","CBA","ABC")


def load(root):
    def read(name):
        return json.loads((ROOT/"results/s1"/name).read_text(encoding="utf8"))["clips"]
    full, den, fixed = read("hires.json"),read("density.json"),read("lattice/fixed3072.json")
    frames, expected = {}, {}
    for name, folder in CLIPS.items():
        seq = Sequence(root/folder/"sequence.json",1)
        record = full[name]
        hashes = record["inputs"]
        if (seq.sha!=record["manifest"] or hashes!=fixed[name]["inputs"] or hashes!=den[name]["inputs"]):
            raise AssertionError("different input receipts")
        frames[name] = []
        for f,key in zip(seq.mapping(),hashes,strict=True):
            frame,sha = prepare(f,np.array(record["origin"]),record["factor"])
            if sha!=key:
                raise AssertionError("changed sensor input")
            frames[name].append(frame)
        expected[name] = dict(A=record["state"], B=den[name]["budgets"]["3072"]["state"],
                              C=fixed[name]["state"])
    return frames,expected


def run(arm,frames,targets):
    results = {}
    for name, clip in frames.items():
        mapper = ARMS[arm]()
        cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        for f in clip:
            mapper.update(f)
        wall = time.perf_counter_ns()-start
        cpu = time.process_time_ns()-cpu
        state = mapper.fingerprint
        if state!=targets[name][arm]:
            raise AssertionError(f"unexpected {name} end state for {arm}")
        results[name] = dict(n=len(clip),wall_ms=wall/1.e6,cpu_ms=cpu/1.e6,state=state,
                             points=len(mapper.counts))
    totals = {key:sum(r[key] for r in results.values()) for key in ("wall_ms","cpu_ms","n")}
    print(arm,totals,flush=True)
    return dict(arm=arm,scenes=results,total=totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a fresh output")
    env = {k:os.getenv(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}
    if set(env.values())!={"1"}:
        p.error("set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    t = time.perf_counter_ns()
    frames,expected = load(a.root)
    data = dict(scope="CPU update loops only; frozen RGB-D and known poses in memory",
                labels=dict(A="full48",B="full3072",C="fixed3072"),platform=platform.system(),
                cpu=platform.processor(),threads=env,torch=str(torch.__version__),numpy=np.__version__,
                prepare_ms=(time.perf_counter_ns()-t)/1.e6,orders=ORDERS)
    data["warmup"] = [run(k,frames,expected) for k in ARMS]
    data["runs"] = [[run(k,frames,expected) for k in order] for order in ORDERS]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    main()
