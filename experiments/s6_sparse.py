"""Score out-of-room marginal predictions. Query outcomes do not enter inference."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s6_expert import S6,FOLDS,SEEDS,inputs,restore,digest,save_json
from experiments.s6_decisions import load,parameters
from splatgain.callvalue import route
from splatgain.hurdle import Hurdle


def get_model(a,n,s):
    r = next(t for t in json.loads((S6/"hurdle.json").read_bytes())["fits"] if (t["held"],t["seed"])==(n,s))
    if set(r["train"])!=set(FOLDS)-{n}:
        raise ValueError("bad split")
    return restore(Hurdle(),a.hurdle/f"{n}_{s}.npz",r["weights"])


@torch.no_grad()
def predict(a):
    episodes = {}
    for n in FOLDS:
        obs,_ = inputs(a,n)
        x,c,r = [torch.from_numpy(obs[k]) for k in ("x","c","r")]
        info = json.loads((ROOT/"results/s2/maps.json").read_bytes())["clips"][n]
        for s in SEEDS:
            nets = load(a,n,s)
            h = get_model(a,n,s)
            local = nets["base"](x,c)
            if digest(local.numpy())!=nets["selection"]["prediction"]:
                raise ValueError("prediction drift")
            rates = h(x.flatten(0,1),local.flatten(0,1),r.float().flatten())[0].reshape(len(x),48,2,2,2).numpy()
            masks = {}
            for k,price in (("charged",.025),("low",.0025),("positive",0.)):
                masks[k] = [route(v,counts,info["events"][3*j+2]["points"],nets["cost"],price=price).tolist()
                    for j,(v,counts) in enumerate(zip(rates,obs["c"],strict=True))]
            key = f"{n}_{s}"
            np.save(a.folder/(key+".npy"),rates,allow_pickle=False)
            episodes[key] = dict(hash=digest(rates),selection=masks)
    save_json(a.output,dict(episodes=episodes))


def audit(a):
    doc = json.loads((S6/"sparse.json").read_bytes())["episodes"]
    other = json.loads((S6/"extra.json").read_bytes())["clips"]
    ref = json.loads((S6/"audit.json").read_bytes())["clips"]
    out = {}
    for n in FOLDS:
        for s in SEEDS:
            key = f"{n}_{s}"
            y = np.load(a.folder/(key+".npy"),allow_pickle=False)
            if digest(y)!=doc[key]["hash"]:
                raise ValueError("sparse predictions changed")
            with np.load(a.audit/(key+".npz"),allow_pickle=False) as f:
                v = f["values"]
                if digest(v,f["changed"])!=ref[n][str(s)]["hash"]:
                    raise ValueError("different audit")
            with np.load(a.calls/f"meeting_{key}.npz",allow_pickle=False) as f:
                truth = f["changes"][...,1]
            scores = y[...,0]-y[...,1]
            out[key] = {}
            for name,indices in dict(doc[key]["selection"],all=[e["sites"]["full"] for e in other[n][str(s)]["events"]]).items():
                mask = np.zeros(y.shape[:2],bool)
                for i,idx in enumerate(indices):
                    mask[i,idx] = True
                m = mask[:-1]
                out[key][name] = dict(selected=int(mask.sum()),
                    observed=truth[m].sum(0).tolist(),predicted=scores[:-1][m].sum(0).tolist(),
                    error=abs(scores[:-1][m]-truth[m]).sum(0).tolist(),
                    reference=v[mask][...,3].sum(0).tolist())
    save_json(a.output,dict(episodes=out))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    parameters(p)
    p.add_argument("mode",choices=("predict","audit"))
    for k in ("inputs","probe","folder","hurdle","calls","audit","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.mode=="predict":
        a.folder.mkdir(exist_ok=False,parents=True)
        predict(a)
    else:
        audit(a)
