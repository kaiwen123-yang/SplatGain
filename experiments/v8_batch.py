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


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] != ["build"]:
        raise ValueError("use build")
    launch()
