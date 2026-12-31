"""Fit first. Require every archive and all curves before reading a single query."""
import os
import sys
from experiments.v4_queue import ROOT, run
from experiments.v4_sources import read
from experiments.v4_controls import save

METHODS = ("average", "marginal")
FOLDS = ("1", "2", "3")
STEPS = (24, 96, 288, 768)


def score(n, method, camera):
    from experiments.v8_grade import evaluate
    from experiments.v8_store import init, reopen
    from experiments.v8_optimize import ARMS
    init()
    folder = ROOT / "fit_surface" / method / n
    fields = dict(reopen(folder, ARMS))
    rows, summary = evaluate(n, fields, camera, [(a, "mix_rgb") for a in ARMS])
    for suffix, data in (("bands", rows), ("quality", summary)):
        save(f"fit_{method}_{n}_{camera}_{suffix}", [dict(method=method, **r) for r in data])


def launch():
    fit, grade = {}, {}
    for method in METHODS:
        for n in FOLDS:
            stem = f"fit_surface/{method}/{n}/"
            names = [stem + f"step{i}.bin" for i in STEPS] + [stem + "sealed.json", f"results/opt_{method}_{n}.csv"]
            fit[method + n] = (set(), "v8_optimize", [n, method], names)
    for method in METHODS:
        for n in FOLDS:
            for camera in ("x1", "previous"):
                key = "_".join((method, n, camera))
                files = [f"results/fit_{key}_{t}.csv" for t in ("bands", "quality")]
                grade[key] = (set(fit), "v8_opt_queue", [n, method, camera], files)
    run("renderfit", {**fit, **grade}, 6)
    for name in ("bands", "quality"):
        save("fit_" + name, [r for key in grade for r in read(ROOT / "results" / f"fit_{key}_{name}.csv")])
    save("fit_cost", [v for m in METHODS for n in FOLDS
                      for v in read(ROOT / "results" / f"opt_{m}_{n}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        score(*sys.argv[1:])
    else:
        launch()
