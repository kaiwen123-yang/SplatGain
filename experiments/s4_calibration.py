"""Offline forecast diagnostics on held map frames, after the decision file is sealed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_inputs import FOLDS,write,digest


def run(a):
    data = a.source.read_bytes()
    x = json.loads(data)
    truth_lock = json.loads((ROOT/"results/s4/targets.json").read_bytes())["clips"]
    result = {}
    for n in FOLDS:
        rec = x["clips"][n]
        with np.load(a.label/(n+".npz"),allow_pickle=False) as f:
            if digest(f["events"],f["unknown"],f["seen"])!=truth_lock[n]["hash"]:
                raise ValueError("target drift")
            if str(f["manifest"])!=rec["manifest"] or f["identities"].tolist()!=[e["cohort_hash"] for e in rec["events"]]:
                raise ValueError("cohort drift")
            y = f["events"][:-1,:,:2,:,1,:].mean(2).astype(float)
            active = f["counts"][:-1]>0
        per = {}
        for fit in x["fits"]:
            if n!=fit["held"]:
                continue
            k = fit["design"]
            if k not in ("physical","local","physical_six","local_six","physical_long","local_long",
                         "physical_log","local_log","physical_scaled","local_scaled","physical_split","local_split"):
                continue
            seed = fit["seed"]
            raw = np.load(a.cache/f"{n}_{k}_{seed}.npy",allow_pickle=False)
            if digest(raw)!=fit["forecast"] or n in fit["train"]:
                raise ValueError("different forecast or invalid split")
            p,t = raw[:-1][active].astype(float),y[active]
            total = t.sum((0,1))
            # Per-class totals over all offered alternatives; selected policies must be scored separately.
            stats = dict(valid=len(p),observed=total.tolist(),predicted=p.sum((0,1)).tolist(),
                         absolute=np.abs(p-t).sum((0,1)).tolist())
            stats["net_absolute"] = float(np.abs((p-t)[...,:3].sum(-1)-(p-t)[...,3:].sum(-1)).sum())
            stats.update(maximum=p.max((0,1)).tolist(),observed_max=t.max((0,1)).tolist(),
                         mass_over_ten=(t*(t>10)).sum((0,1)).tolist())
            per[f"{k}_{seed}"] = stats
        result[n] = per
    return dict(decisions=sha256(data).hexdigest(),clips=result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source","cache","label","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    write(a.output,run(a))
