"""Seal all actions and lifetime controls before opening independent cameras."""
import argparse
from pathlib import Path
import sys
from hashlib import sha256
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s6_expert import S5,S6,ALL,SEEDS,FOLDS,tag,inputs,restore,Direct,digest,save_json,PointExpert
from experiments.s6_calls import encode
from splatgain.callvalue import Benefit
from splatgain.duration import Value
from splatgain.allocation import choose_sites,project
from splatgain.opportunity import Opportunity
from splatgain.birth import MENU

ROUTES = {"local":("base","attention","normal"),"call":("joint","attention","normal"),
          "matched":("joint","mlp","normal"),"own":("own","mlp","normal"),
          "wrong":("joint","attention","wrong"),"current":("joint","attention","current"),
          "off":("joint","attention","off"),"uniform":("joint","attention","uniform"),
          **{k:(k,"attention","normal") for k in ("full","random","conflict","gap","regret","early",
             "end","robust","no_price","raw","consensus","agree")}}
EXTRA = {**{k:(k,"attention","normal") for k in ("fixed","fixed_random","fixed_conflict",
             "fixed_regret","no_price_random","discount")},
         **{k+"_mlp":(k,"mlp","normal") for k in ("fixed","no_price","discount","full")},
         **{k+"_"+r:(k,"attention",r) for k in ("fixed","no_price") for r in ("wrong","current","off")}}
# Same actions, different duration. Crossed comparisons distinguish who acts from how long.
ARMS = {**{k:(k,"learned") for k in ROUTES},
        **{f"{k}_{d}":(k,d) for k in ("local","call","matched") for d in ("tier","one","permanent","outer")},
        "call_immediate":("call","immediate"),"call_vote":("call","vote")}


def load(a,n,s):
    names = tuple(k for k in FOLDS if k!=n)
    def read(k):
        return json.loads((S6/k).read_bytes())["fits"]
    e = {v["key"]:v for v in read("experts.json")}
    base = json.loads((S5/"select.json").read_bytes())["clips"][n][str(s)]
    prev = json.loads((S5/"gate.json").read_bytes())["fits"]
    prev = next(v for v in prev if (v["held"],v["kind"],v["seed"])==(n,"primary",s))
    if set(base["train"])!=set(names) or set(prev["train"])!=set(names):
        raise ValueError("local split")
    local = restore(Direct("local"),a.local/f"{n}_base_{s}.npz",base["weights"])
    upper = restore(Opportunity(),a.upper/f"{n}_primary_{s}.npz",prev["weights"])
    experts,forecasts = {},{}
    for k in ("attention","mlp"):
        key = tag(names,s,k)
        if set(e[key]["train"])!=set(names):
            raise ValueError("expert split")
        experts[k] = restore(PointExpert(k),a.experts/(key+".npz"),e[key]["weights"])
        if n in FOLDS:
            forecasts[k] = {r:encode(v) for r,v in e[key]["outputs"][n]["choices"].items()}
    gates,values = {},{}
    cost = None
    for k,folder,head,collection in (("gate",a.gate,Benefit,gates),("value",a.value,Value,values)):
        for v in read(k+".json"):
            if v["held"]!=n or v["seed"]!=s:
                continue
            if set(v["train"])!=set(names):
                raise ValueError("gate or duration split")
            kind = v["kind"]
            collection[kind] = restore(head(),folder/f"{n}_{kind}_{s}.npz",v["weights"])
            if k=="gate":
                cost = v["cost"]
    return dict(base=local,upper=upper,experts=experts,forecast=forecasts,gates=gates,
                values=values,cost=cost,selection=base)


@torch.no_grad()
def freeze(n,s,a,routes):
    nets = load(a,n,s)
    obs,tokens = inputs(a,n)
    local = nets["base"](torch.from_numpy(obs["x"]),torch.from_numpy(obs["c"])).numpy()
    if digest(local)!=nets["selection"]["prediction"]:
        raise ValueError("unmatched baseline")
    info = json.loads((ROOT/"results/s2/maps.json").read_bytes())["clips"][n]
    events,expected = [],[]
    for i,(x,p,r,c) in enumerate(zip(obs["x"],local,obs["r"],obs["c"],strict=True)):
        saved = nets["selection"]["events"][i]
        original = np.array(list(map(int,saved["actions"])))
        points = info["events"][3*i+2]["points"]
        orders,pred = choose_sites(x,p,r,c,points,nets["cost"],s,i,nets["gates"],nets["upper"])
        expected.append(pred)
        choices = {}
        for label,(policy,kind,intervention) in routes.items():
            idx = orders[policy]
            proposal = original.copy()
            proposal[idx] = nets["forecast"][kind][intervention][i,idx]
            choices[label] = "".join(map(str,project(proposal,r)))
        events.append(dict(after=saved["after"],n=saved["n"],cohort_hash=saved["cohort_hash"],
            proposals=choices,sites={k:v.tolist() for k,v in orders.items()},points=points))
    expected = np.stack(expected)
    np.save(a.folder/f"{n}_{s}.npy",expected,allow_pickle=False)
    return dict(events=events,hash=digest(expected),cost=nets["cost"])


def parameters(p):
    for k in ("local","upper","gate","experts","value"):
        p.add_argument("--"+k,type=Path,required=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    parameters(p)
    p.add_argument("--extra",action="store_true")
    for k in ("inputs","probe","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    routes = EXTRA if a.extra else ROUTES
    arms = ({**{k:(k,"learned") for k in EXTRA},
             **{k+"_"+d:(k,d) for k in ("fixed","no_price","fixed_mlp","no_price_mlp")
                for d in ("tier","outer")}} if a.extra else ARMS)
    clips = {n:{s:freeze(n,s,a,routes) for s in SEEDS} for n in FOLDS}
    source = {k:sha256((S6/(k+".json")).read_bytes()).hexdigest() for k in ("experts","gate","value","calls")}
    save_json(a.output,dict(menu=MENU,arms=arms,routes=routes,source=source,clips=clips))
