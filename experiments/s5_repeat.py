"""Repeat equal-cadence tests of the three tiered controls with the remaining seeds."""
from argparse import ArgumentParser
import sys
import json
from pathlib import Path
import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_live import S5,Policy,policies,load_models,produce,FOLDS,Tiled,frames,save_json
from experiments.s4_deadline import evaluate


def run(n,a):
    source = json.loads((S5/f"durable/{n}.json").read_bytes())
    rules = policies("durable")[0]
    selected = {k:rules[k] for k in ("tier_base","tier_long","tier_mlp")}
    nets = load_models(n,a,selected,(29,47))
    jobs = {f"{k}_{s}":(cfg,s) for s in (29,47) for k,cfg in selected.items()}
    jobs = {"keep":(Policy("keep"),None),**jobs}
    seq,items,origin,factor = frames(n,a.work)
    backend = Tiled("cuda")
    produce(items[:3],nets,*jobs["tier_long_29"],backend)
    orders = [list(jobs),list(jobs)[::-1]]
    maps,measure = {},{}
    for i,order in enumerate(orders):
        for k in order:
            actual,states,trial = produce(items,nets,*jobs[k],backend,all_frames=True)
            if any(v!=source["arms"][k][field] for field,v in actual.items()):
                raise ValueError(("different actions, weights or map states",n,k))
            if not i:
                maps[k] = states
            measure.setdefault(k,[]).append(trial)
        print(n,i,flush=True)
    queries = seq.scoring()
    result = {}
    for k,series in measure.items():
        result[k] = evaluate(series,source["arms"][k],maps[k],queries,origin,factor,backend)
    return dict(manifest=seq.sha,orders=orders,timing=measure,deadlines=result)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    for k in ("local","primary","retry","folder"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--names",nargs="+",choices=(*FOLDS,"meeting"),default=(*FOLDS,"meeting"))
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    a.folder.mkdir(exist_ok=True,parents=True)
    for n in a.names:
        path = a.folder/(n+".json")
        if path.exists():
            raise FileExistsError(path)
        save_json(path,run(n,a))
