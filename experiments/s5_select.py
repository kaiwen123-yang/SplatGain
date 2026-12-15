"""Freeze local predictions and exact-count position controls. No query reads."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_inputs import FOLDS,digest
from experiments.s2_fit import SEEDS
from experiments.s4_direct import fit,state
from splatgain.selection import initial,select
from splatgain.direct import Direct

S5 = ROOT/"results/s5"
ROUTES = {"mixed":("mixed",.25),"random":("random",.25),"gap":("gap",.25),
          "high":("high",.25),"conflict":("conflict",.25),"full":("all",1.),
          "eighth":("mixed",.125),"half":("mixed",.50)}


def save_json(path,data):
    with path.open("x",encoding="utf8",newline="") as stream:
        json.dump(data,stream,separators=(",",":"),allow_nan=False)
        stream.write("\n")


def data(a,n,teacher):
    with np.load(a.inputs/(n+".npz"),allow_pickle=False) as f:
        x = dict(f)
    ref = json.loads((S5/"inputs.json").read_bytes())["clips"][n]
    if str(x["manifest"])!=ref["manifest"] or digest(x["x"],x["t"],x["c"],x["r"])!=ref["hash"]:
        raise ValueError("different observations")
    if not teacher:
        return x
    with np.load(a.label/(n+".npz"),allow_pickle=False) as f:
        prev = json.loads((ROOT/"results/s4/targets.json").read_bytes())["clips"][n]
        if digest(f["events"],f["unknown"],f["seen"])!=prev["hash"] or f["identities"].tolist()!=x["ids"].tolist():
            raise ValueError("teacher drift")
        y = f["events"][:-1,:,:2,:,1,:].mean(2)
        return x["x"][:-1],x["c"][:-1],y.reshape(*y.shape[:-1],2,3).sum(-1)


def checkpoint(model,path):
    np.savez(path,**{k:v.numpy() for k,v in model.state_dict().items()})
    return state(model)


def restore(model,path,expected):
    with np.load(path,allow_pickle=False) as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    if state(model)!=expected:
        raise ValueError("wrong weights")
    return model.eval()


def worker(task):
    a,n,s = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names = [k for k in FOLDS if k!=n]
    arrays = [data(a,k,True) for k in names]
    train = tuple(torch.from_numpy(np.concatenate(t)) for t in zip(*arrays,strict=True))
    m = fit(train,"local",s)
    weights = checkpoint(m,a.weights/f"{n}_base_{s}.npz")
    control = json.loads((ROOT/f"results/s4/direct/{n}.json").read_bytes())["arms"][f"local_{s}"]
    if weights!=control["weights"]:
        raise ValueError("local S4 control mismatch")
    result = dict(train=names,weights=weights)
    if n in FOLDS:
        v = data(a,n,False)
        with torch.no_grad():
            pred = m(torch.from_numpy(v["x"]),torch.from_numpy(v["c"])).numpy()
        rows = []
        for i,(x,c,y) in enumerate(zip(v["x"],v["c"],pred,strict=True)):
            action,margin = initial(y,c)
            masks = {tag:select(x,c,margin,mode,rate,s,i).tolist() for tag,(mode,rate) in ROUTES.items()}
            rows.append(dict(actions="".join(map(str,action)),groups=masks,margin=margin.tolist(),
                             cohort_hash=str(v["ids"][i]),n=int(c.sum()),after=3*i+3))
        result.update(manifest=str(v["manifest"]),events=rows,prediction=digest(pred))
    return n,s,result


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("inputs","label","weights","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    a.weights.mkdir(exist_ok=False,parents=True)
    rooms = (*FOLDS,"meeting")
    tasks = [(a,n,s) for n in rooms for s in SEEDS]
    results = {n:{} for n in rooms}
    with ProcessPoolExecutor(a.workers) as pool:
        for n,s,d in pool.map(worker,tasks):
            results[n][str(s)] = d
            print(n,s,flush=True)
    save_json(a.output,dict(clips=results,routes=ROUTES,torch=str(torch.__version__)))
