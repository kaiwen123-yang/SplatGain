"""One verified training campaign, then all real fields, then scoring. No late map writes."""
import json
import os
from experiments.v4_queue import ROOT, run, sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_learn import KINDS, SEEDS
from experiments.v8_write import ARMS
from experiments.v8_data import DEV


def require_models():
    gate = json.loads((ROOT / "receipts/ray_learn.json").read_text())
    assert set(gate["done"]) == {f"{n}_{kind}" for n in SEEDS for kind in KINDS} and not gate["failed"]
    for tag, digest in gate["done"].items():
        file = ROOT / f"receipts/ray_learn_{tag}.json"
        assert sha(file) == digest
        rec = json.loads(file.read_text())
        assert rec["exit"] == 0
        for name, expected in rec["outputs"].items():
            assert sha(ROOT / name) == expected


def launch():
    require_models()
    maps, scores = {}, {}
    for s in DEV:
        files = [f"ray_fields/{s}/{a}.bin" for a in ARMS]
        files.extend([f"ray_fields/{s}/sealed.json", f"results/ray_write_{s}.csv"])
        maps["build_" + s] = (set(), "v8_write", [s], files)
    for s in DEV:
        scores["score_" + s] = (set(maps), "v8_panel", [s], [f"results/ray_panel_{s}.csv"])
    run("ray_fields", {**maps, **scores}, 6)
    for key in ("write", "panel"):
        save("ray_" + key, [r for s in DEV for r in read(ROOT/"results"/f"ray_{key}_{s}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    launch()
