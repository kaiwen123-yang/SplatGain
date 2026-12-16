"""Post-hoc decomposition of proposal quality and routing. Forbidden as a fit input."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_inputs import write,digest,FOLDS

S6 = ROOT/"results/s6"


def run(a):
    decisions = json.loads((S6/"extra.json").read_bytes())["clips"]
    ref = json.loads((S6/"audit.json").read_bytes())["clips"]
    sparse = json.loads((S6/"sparse.json").read_bytes())["episodes"]
    clips = {}
    for n in FOLDS:
        per = {}
        for s,v in decisions[n].items():
            with np.load(a.audit/f"{n}_{s}.npz",allow_pickle=False) as f:
                effects = f["values"]
                if digest(effects,f["changed"])!=ref[n][s]["hash"]:
                    raise ValueError("different outcomes")
            for j,e in enumerate(v["events"]):
                active = np.asarray(e["sites"]["full"])
                k = len(e["sites"]["fixed"])
                for m,model in enumerate(("attention","mlp")):
                    d = effects[j,:,m,:,3]
                    avg = d.mean(1)
                    oracle = active[np.argsort(-avg[active],kind="stable")[:k]]
                    selectors = {name:e["sites"][name] for name in
                                ("full","fixed","fixed_random","fixed_regret","fixed_conflict","no_price")}
                    selectors["sparse"] = sparse[f"{n}_{s}"]["selection"]["positive"][j]
                    selectors["oracle"] = oracle[avg[oracle]>0]
                    for tag,ids in selectors.items():
                        z = d[np.asarray(ids,int)]
                        summary = np.stack(((z>0).sum(0),(z<0).sum(0),np.maximum(z,0).sum(0),
                                           np.minimum(z,0).sum(0),z.sum(0)))
                        arm = per.setdefault(model,{}).setdefault(tag,dict(stats=np.zeros((5,2),int),count=0))
                        arm["stats"] += summary
                        arm["count"] += len(ids)
        for models in per.values():
            for row in models.values():
                row["stats"] = row["stats"].tolist()
        clips[n] = per
    return dict(clips=clips,columns=["arrival","final"],rows=["beneficial","adverse","positive_sum",
                                                              "negative_sum","net"])


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    write(a.output,run(a))
