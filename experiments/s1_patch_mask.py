"""Correction pass: hard-mask unobserved keys and match both time horizons."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch
from s1_patch import (ROOT,CLIPS,SEEDS,assemble,fit,states,poses,score,summarize,
                      choose,CENTRES)
from splatgain.regional import veto


def evaluate(args):
    original = json.loads((ROOT/"results/s1/patch_veto.json").read_text())
    data = {}
    for key in CLIPS:
        with np.load(args.folder/(key+".npz"),allow_pickle=False) as f:
            data[key] = dict(f)
    results = {}
    for key,rel in CLIPS.items():
        d = data[key]
        x = torch.from_numpy(d["features"])
        count = torch.from_numpy(d["counts"])
        actions = {"keep":np.zeros_like(d["counts"])}
        for seed in SEEDS:
            m = fit(assemble(data,key),"visible",seed)
            with torch.no_grad():
                pred = m(x,CENTRES.expand(len(x),-1,-1))
                proposal = choose(pred,count).masked_fill(x[...,1].sum(2)==0,0).numpy()
            actions[f"visible_{seed}"] = proposal
            actions[f"filtered_{seed}"] = veto(d["features"],proposal)
        factor = 1. if key=="bonn" else .256
        seq,frames,base,prefixes = states(args.work/rel/"sequence.json",factor)
        if seq.sha!=str(d["sequence"]) or [m.fingerprint for m,_ in prefixes]!=d["states"].tolist():
            raise ValueError("input mismatch")
        qs = poses(seq.scoring(),base,factor)
        result = results[key] = dict(no_observed_keys=int((x[...,1].sum(2)==0).sum()))
        for lag in (0,1):
            rows = []
            prev = original["clips"][key][str(lag)]["events"]
            for i,ref in enumerate(prev):
                mapper,masks = prefixes[i]
                r = score(mapper,masks,frames[3*i+2],qs[i+lag],actions,i)
                if r["rows"]["keep"]!=ref["rows"]["keep"] or r["uid"]!=ref["uid"]:
                    raise AssertionError("factual readout mismatch")
                rows.append(r)
            paired = []
            for row,ref in zip(rows[:len(qs)-1],prev,strict=False):
                paired.append(dict(rows={**ref["rows"],**row["rows"]}))
            result[str(lag)] = dict(events=rows,totals=summarize(rows),paired=summarize(paired))
            print(key,lag,{k:r["full_10"]["delta"][1] for k,r in result[str(lag)]["totals"].items()},flush=True)
    return dict(scope="Post-hoc correction, same earlier prefixes for paired comparisons.",clips=results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new path")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = evaluate(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as out:
        json.dump(report,out,allow_nan=False,separators=(",",":"))
        out.write("\n")
