"""Check individual cold runs, the ablation, and per-sequence stability."""
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import csv
import json
import sys
from experiments import v3ag_audit as audit

ARMS = ("go", "shared", "dense", "compact", "replace", "repeated")


def compare(folder, mode):
    with patch.multiple(audit, ROOT=folder, ARMS=ARMS):
        result = audit.check(mode)
    with (folder/f"{mode}_scene.csv").open() as f:
        scenes = {(r["arm"], r["scene"]): r for r in csv.DictReader(f)}
    with (folder/f"{mode}_geometry.csv").open() as f:
        g = list(csv.DictReader(f))
    assert len(g) == 36 and len(scenes) == 24
    changes = dict(same_fields=sum(int(r["geometry_same"]) for r in g),
                   largest_mean_um=max(float(r["mean_um"]) for r in g),
                   worst_readout_pp=max(abs(float(r["depth_delta_pp"])) for r in g))
    ablation = []
    for key in ("dense", "repeated", "replace"):
        for metric in ("psnr", "ssim", "lpips"):
            obs = {s: float(scenes["shared",s][metric])-float(scenes[key,s][metric]) for s in audit.SCENES}
            ablation.append(dict(control=key, metric=metric, by_scene=obs, mean=mean(obs.values())))
    return dict(**result, geometry=changes, radiometry=ablation)


if __name__ == "__main__":
    assert __debug__
    root = (Path(sys.argv[1]) if len(sys.argv)>1 else
            Path(__file__).resolve().parents[1]/"results/v3ap/interleaved")
    print(json.dumps({key: compare(root, key) for key in ("raw", "fixed")}, indent=2, allow_nan=False))
