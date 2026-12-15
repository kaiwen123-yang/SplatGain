"""Development-only 2x2 check of input vs supervision footprint alignment."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import generate,Tiled,FOLDS
from experiments.s2_inputs import OUT,write


def refit(args):
    import torch
    from experiments.s2_fit import training,data_for,fit,prediction
    folder,old,k,seed,held,aligned = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names = [n for n in FOLDS if n!=held]
    d = data_for(folder,names)
    if not aligned:
        for n in names:
            with np.load(old/(n+".npz"),allow_pickle=False) as raw:
                d[n]["targets"] = raw["targets"]
    net,trace = fit(k,seed,training(d,names,True))
    with np.load(folder/(held+".npz"),allow_pickle=False) as f:
        x,c = torch.from_numpy(f["features"]),torch.from_numpy(f["counts"])
    label = k+("_aligned_" if aligned else "_input_")+str(seed)
    return held,label,prediction(net,x,c),trace


def calculate(a):
    import torch
    from experiments.s2_fit import SEEDS,rule,actions
    torch.set_num_threads(1)
    original = json.loads((OUT/"retarget.json").read_bytes())["clips"]
    lock = json.loads((OUT/"decisions.json").read_bytes())["clips"]
    checks = {}
    for name in FOLDS:
        with np.load(a.folder/(name+".npz"),allow_pickle=False) as f:
            x,c = torch.from_numpy(f["features"]),torch.from_numpy(f["counts"])
            with np.load(a.paired/(name+".npz"),allow_pickle=False) as ref:
                np.testing.assert_array_equal(f["targets"],ref["consistent"])
            checks[name] = actions(rule(x),c)
            ids = f["identities"].tolist()
        for i,row in enumerate(original[name]["events"]):
            if row["cohort_hash"]!=ids[i]:
                raise ValueError("different cohort")
            choices = row["choices"]
            for key in list(choices):
                if "_allpixels_" in key:
                    del choices[key]
            choices["geometry"] = lock[name]["events"][i]["choices"]["geometry"]
            choices["geometry_aligned"] = checks[name][i]
    jobs = [(a.folder,a.features,k,s,n,j) for n in FOLDS for j in (False,True)
            for k in ("mlp","coupled") for s in SEEDS]
    traces = []
    with ProcessPoolExecutor(5) as pool:
        for n,k,values,trace in pool.map(refit,jobs):
            for v,row in zip(values,original[n]["events"],strict=True):
                row["choices"][k] = v
            traces.append(dict(held=n,model=k,trace=trace))
    write(a.output,dict(clips=original,traces=traces))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["features","fit"])
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--features",type=Path)
    p.add_argument("--paired",type=Path)
    p.add_argument("--output",type=Path)
    a = p.parse_args()
    if a.phase=="features":
        a.folder.mkdir(exist_ok=False,parents=True)
        backend = Tiled("cuda",blur_var=.09/16.)
        for name in FOLDS:
            np.savez(a.folder/(name+".npz"),**generate(name,a.work,backend))
            print(name,flush=True)
    else:
        if None in (a.features,a.output,a.paired) or a.output.exists():
            p.error("specify --features, --paired and a fresh --output")
        calculate(a)
