"""Change only the supervision grid. Four previous development rooms only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_fit import FOLDS,SEEDS,fit,prediction,data_for,training
from experiments.s2_inputs import OUT,write,digest


def job(args):
    target,kind,seed,mode,folder,aligned = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    refs = json.loads((OUT/"alignment.json").read_bytes())["clips"]
    train = [name for name in FOLDS if name!=target]
    data = data_for(folder,train)
    for name,d in data.items():
        if digest(d["targets"])!=refs[name]["targets"]["original"]["hash"]:
            raise ValueError("changed original targets")
        with np.load(aligned/(name+".npz"),allow_pickle=False) as new:
            d["targets"] = new[mode]
        if digest(d["targets"])!=refs[name]["targets"][mode]["hash"]:
            raise ValueError("changed new targets")
    model,trace = fit(kind,seed,training(data,train,True))
    with np.load(folder/(target+".npz"),allow_pickle=False) as d:
        x,count = [torch.from_numpy(d[k]) for k in ("features","counts")]
    return target,f"{kind}_{mode}_{seed}",prediction(model,x,count),trace


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--aligned",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose new path")
    previous = json.loads((OUT/"decisions.json").read_bytes())["clips"]
    records = {n:previous[n] for n in FOLDS}
    for r in records.values():
        for ev in r["events"]:
            ev["choices"] = {k:v for k,v in ev["choices"].items()
                             if k=="wide" or (k.startswith(("mlp_","coupled_")) and "_joint_" in k)}
    jobs = [(n,k,s,m,args.folder,args.aligned) for n in FOLDS for k in ("mlp","coupled")
            for s in SEEDS for m in ("consistent","allpixels")]
    traces = []
    with ProcessPoolExecutor(5) as pool:
        for name,k,choices,trace in pool.map(job,jobs):
            for row,v in zip(records[name]["events"],choices,strict=True):
                row["choices"][k] = v
            traces.append(dict(target=name,name=k,trace=trace))
    write(args.output,dict(scope="Additional matched supervision after the main comparison.",clips=records,traces=traces))
