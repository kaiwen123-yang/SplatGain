"""Timed separately from the raw pipeline. Test narrow proposals and their two sides."""
import os
from time import perf_counter
import sys

import torch

from experiments.v4_queue import ROOT, run, atomic
from experiments.v4_sources import read, TUM, ETH, SCAN
from experiments.v4_controls import save
from experiments.v8_data import STORE, verify, LAPS
from experiments.v8_expose import stream
from experiments.v8_store import init, gpu, parts, store, reopen
from splatgain.v5_wire import encode
from splatgain.v8_profiles import candidates, witnesses, surfaces


SITES = {"scan": SCAN, "transfer": TUM + ETH + LAPS}
KINDS = ("unchecked", "round", "tiny", "contour")
CONTROLS = ("front", "back", "near", "strict", "uncapped")
ROOTS = ROOT/"boundaries"


@torch.inference_mode()
def build(s):
    init()
    verify(s)
    out = ROOTS/s
    out.mkdir(exist_ok=False, parents=True)
    tic = perf_counter()
    data = (STORE/s/"input.bin").read_bytes()
    cut = 4 + int.from_bytes(data[:4], "little")
    _, g = parts(data)
    count = len(g)
    t,k,z,c = stream(s)
    pts = candidates(t,k,z,c, min(800000,12*count))
    tests = [witnesses(t,k,z,p) for p in pts]
    torch.cuda.synchronize()
    started = perf_counter()
    meta, records = [], []
    for key in KINDS:
        start = perf_counter()
        arrays,info = [],[]
        for i, budget in enumerate((count//2,count-count//2)):
            q,b = surfaces(t,k,pts[i],tests[i],budget,i==1,key)
            arrays.append(q)
            info.append(b)
        blob = data[:cut] + encode(torch.cat(arrays).cpu().numpy())
        assert blob[:cut] == data[:cut]
        records.append(store(out,key,blob,len(data)))
        meta.append(dict(scene=s, arm=key, writes=len(t), size=len(blob), candidate_s=started-tic,
                         select_encode_s=perf_counter()-start, peak=torch.cuda.max_memory_allocated(),
                         **{p+"_"+a:v for p,r in zip(("fore","back"),info,strict=True)for a,v in r.items()}))
        print(meta[-1], flush=True)
    atomic(out/"sealed.json",records)
    save("boundary_build_"+s,meta)


def extra_fields(s):
    for name,blob in reopen(ROOTS/s,KINDS):
        a,b = [gpu(g) for g in parts(blob)]
        n = len(b)//2
        yield name, (a,b[:n],b[n:]), "contour"
        if name == "contour":
            for mode in CONTROLS:
                yield mode, (a,b[:n],b[n:]), mode
            yield "merged", (a,b), "mix_rgb"


@torch.inference_mode()
def grade(s):
    from experiments.v8_panel import maps,score,validate
    init()
    fields = [t for t in maps(s, False) if t[0] in ("compact","separate")]
    fields.extend(extra_fields(s))
    rows = score(s,fields)
    validate(s,rows)
    for r in rows[2:]:
        assert r["ok10"]-rows[1]["ok10"] == r["vs_fix"]-r["vs_break"]
    save("boundary_map_"+s,rows)


def queue(tag):
    sites = SITES[tag]
    jobs = {}
    for s in sites:
        files = [f"boundaries/{s}/{k}.bin"for k in KINDS]
        jobs["build_"+s] = (set(),"v8_profiles",["build",s],files+[
            f"boundaries/{s}/sealed.json",f"results/boundary_build_{s}.csv"])
    deps = set(jobs)
    for s in sites:
        jobs["grade_"+s] = (deps,"v8_profiles",["grade",s],[f"results/boundary_map_{s}.csv"])
    run("boundary_"+tag,jobs,5)
    for phase in ("build","map"):
        save(f"boundary_{tag}_{phase}",[v for s in sites for v in read(ROOT/"results"/f"boundary_{phase}_{s}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv)==2:
        queue(sys.argv[1])
    else:
        action, scene = sys.argv[1:]
        assert scene in SITES["scan"]+SITES["transfer"]
        {"build":build,"grade":grade}[action](scene)
