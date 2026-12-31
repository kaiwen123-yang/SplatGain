"""Finite six-worker queue. A score can start only after complete validated map receipts."""
import os
import sys
from experiments.v4_queue import ROOT, run
from experiments.v4_sources import read
from experiments.v4_controls import save

FOLDS = ("1", "2", "3")
PHASES = ("sparse", "dense")
ARMS = ("identity", "color", "shift", "free", "size", "combined")


def launch():
    jobs = {}
    for phase in PHASES:
        for n in FOLDS:
            folder = f"reobserve/{phase}/{n}/"
            key = phase + "_" + n
            files = [folder + x for x in ("sealed.json", "source.pt", *(a + ".bin" for a in ARMS))]
            files.extend(f"results/{name}_{key}.csv" for name in ("votes", "cost"))
            jobs[key] = (set(), "v8_build", [n, phase], files)
    run("reobserve", jobs, 6)
    for name in ("votes", "cost"):
        save(name, [r for key in jobs for r in read(ROOT / "results" / f"{name}_{key}.csv")])


def grade():
    # Recheck all input artifacts in this process before any job can see evaluation images.
    launch()
    jobs = {}
    for camera in ("x1", "previous"):
        for phase in PHASES:
            for n in FOLDS:
                key = "_".join((phase, n, camera))
                paths = [f"results/{tag}_{key}.csv" for tag in ("bands", "quality")]
                jobs[key] = (set(), "v8_grade", [n, phase, camera], paths)
    run("exposure", jobs, 6)
    for tag in ("bands", "quality"):
        save(tag, [r for key in jobs for r in read(ROOT / "results" / f"{tag}_{key}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    {"build": launch, "score": grade}[sys.argv[1]]()
