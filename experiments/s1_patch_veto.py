"""Post-hoc control: veto local harm and evaluate the simultaneous edits on two clocks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from s1_patch import ROOT, CLIPS, SEEDS, states, poses, groups, score, summarize
from splatgain.regional import veto


def run(args):
    original = json.loads((ROOT/"results/s1/patch.json").read_text(encoding="utf8"))
    out = {}
    for key,rel in CLIPS.items():
        base = original["clips"][key]
        with np.load(args.folder/(key+".npz"),allow_pickle=False) as f:
            if base["states"]!=f["states"].tolist():
                raise ValueError("evidence map changed")
            x = f["features"]
        # Decisions are frozen before loading any scoring frame.
        decisions = {name:np.array([list(map(int,e["rows"][name]["actions"])) for e in base["events"]])
                     for name in ("keep","guard",*(f"geometry_{s}" for s in SEEDS))}
        for name,choice in list(decisions.items()):
            if name.startswith("geometry_"):
                decisions["veto_"+name] = veto(x,choice)
        decisions["strict"] = veto(x)
        decisions["twice"] = veto(x,multiple=True)
        factor = 1. if key=="bonn" else .256
        seq,frames,first,maps = states(args.work/rel/"sequence.json",factor)
        if [m.fingerprint for m,_ in maps]!=base["states"]:
            raise ValueError("different prefixes")
        qs = poses(seq.scoring(),first,factor)
        records = {}
        for offset in (0,1):
            events = []
            for i,(m,mask) in enumerate(maps[:len(qs)-offset]):
                row = score(m,mask,frames[3*i+2],qs[i+offset],decisions,i)
                if offset==0:
                    for method in ("keep","guard",*(f"geometry_{s}" for s in SEEDS)):
                        if row["rows"][method]!=base["events"][i]["rows"][method]:
                            raise ValueError("unprotected trial changed")
                events.append(row)
            totals = summarize(events)
            records[str(offset)] = dict(events=events,totals=totals)
            print(key,offset,{k:v["full_10"]["delta"][1] for k,v in totals.items()},flush=True)
        out[key] = records
    return dict(scope="Development only, fixed trial map at two later query views. No subsequent fusion.",clips=out)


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
    r = run(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(r,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
