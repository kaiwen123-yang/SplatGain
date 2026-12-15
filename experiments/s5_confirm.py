"""Solo, interleaved timing for the exploratory two-band policy. No new validation room."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import torch
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_live import S5,Policy,policies,load_models,produce,FOLDS,Tiled,frames,evaluate,save_json
from experiments.s4_deadline import evaluate as deadline, restore as replay
from experiments.s4_live import previous_fit,S3,training,data_for,state,build


def compare(n,a):
    durable,_ = policies("durable")
    safety,_ = policies("safety")
    jobs = {"keep":Policy("keep"),**{k:durable[k] for k in ("tier_base","tier_long","tier_mlp")},
            **{k:safety[k] for k in ("safe_att","safe_mlp")}}
    nets = load_models(n,a,{k:v for k,v in jobs.items() if k!="keep"},(11,))
    seq,items,origin,factor = frames(n,a.work)
    names = [v for v in FOLDS if v!=n]
    strong = previous_fit(S3["mlp_mean"],training(data_for(a.proxy,names),names,True),11)[0]
    ref = json.loads((ROOT/f"results/s3/live/{n}.json").read_bytes())["arms"]["switch_mlp_mean_11"]
    if state(strong)!=ref["weights"]:
        raise ValueError("bad baseline")
    full,low = Tiled("cuda"),Tiled("cuda",blur_var=.09/16)
    prior = {k:json.loads((S5/k/(n+".json")).read_bytes())["arms"] for k in ("durable","safety")}
    for k in ("tier_long","safe_att"):
        produce(items[:3],nets,jobs[k],11,full)
    build(items[:3],"network",low,full,strong,guard="switch",shared=True)
    order = ["keep","strong","tier_base","tier_long","tier_mlp","safe_att","safe_mlp"]
    times,logs,maps = {},{},{}
    for j,keys in enumerate((order,order[::-1])):
        for k in keys:
            if k=="strong":
                original,snaps = build(items,"network",low,full,strong,guard="switch",shared=True)
                events = [e for e in original["events"] if "edit" in e]
                log = dict(centres=original["centres"],states=[e["state"] for e in events],
                     cohorts=[e["edit"]["cohort"] for e in events],actions=[e["edit"]["actions"] for e in events])
                valid = [e["state"] for e in ref["events"] if "edit" in e]
                measure = dict(elapsed=[e["ms"] for e in original["events"]],
                               decision_ms=[e["edit"]["decision_ms"] for e in events])
            else:
                log,all_frames,measure = produce(items,nets,jobs[k],None if k=="keep" else 11,full,True)
                source = prior["safety" if k.startswith("safe") else "durable"]
                valid = source["keep" if k=="keep" else k+"_11"]["states"]
            if (log["centres"]!=ref["centres"] or valid!=log["states"] or
                log["cohorts"]!=[e["edit"]["cohort"] for e in ref["events"] if "edit" in e]):
                raise ValueError((n,k,"control drift"))
            if not j:
                logs[k] = log
                if k!="strong":
                    maps[k] = all_frames
            elif log!=logs[k]:
                raise ValueError("nondeterministic")
            times.setdefault(k,[]).append(measure)
        print(n,j,flush=True)
    maps["strong"] = replay(items,logs["strong"])
    shapes = {k:maps[k][2::3] for k in order}
    evaluate(seq,dict(factor=factor),items,shapes,logs,{},full)
    for k,log in logs.items():
        source = (ref if k=="strong" else prior["safety" if k.startswith("safe") else "durable"][
            "keep" if k=="keep" else k+"_11"])
        for clock in ("arrival","final"):
            if source[clock]["per_view"]!=log[clock]["per_view"]:
                raise ValueError("different reference result")
    queries = seq.scoring()
    checks = {k:deadline(times[k],logs[k],maps[k],queries,origin,factor,full) for k in order}
    return dict(manifest=seq.sha,arms=logs,orders=[order,order[::-1]],timing=times,deadlines=checks)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    for k in ("primary","retry","gate","focus","local","proxy","folder"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--names",nargs="+",choices=(*FOLDS,"meeting"),default=(*FOLDS,"meeting"))
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    a.folder.mkdir(exist_ok=True,parents=True)
    for n in a.names:
        path = a.folder/(n+".json")
        if path.exists():
            raise FileExistsError(path)
        save_json(path,compare(n,a))
