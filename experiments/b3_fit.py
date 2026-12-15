"""Fit only the source split. Save portable float weights and matched-target diagnostics."""
import argparse
from pathlib import Path
import json
import hashlib
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from splatgain.b3.contribution import MODES, targets
from splatgain.b3.model import initialize, predict, objective, select

SEED = 2207
STEPS = 160


def read(folder):
    rows = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            rows.append(dict(z))
    expected = {"bonn": 23, "vista": 35}[folder.name]
    if [int(d["event"]) for d in rows] != list(range(1,expected+1)):
        raise ValueError("incomplete source experiment")
    return rows


def dataset(rows, mode):
    y = [targets(r,mode) for r in rows]
    return {**{k: np.stack([r[k] for r in rows]) for k in ("f", "edges", "attrs")},
            **{k: np.stack([u[k] for u in y]) for k in ("m", "pos", "neg", "interaction")}}


def tensors(data):
    return [torch.tensor(data[k],dtype=torch.long if k=="edges" else torch.float32)
            for k in ("f", "edges", "attrs", "pos", "neg", "interaction")]


def fit(data, risk):
    params = {k: torch.nn.Parameter(torch.from_numpy(v)) for k,v in initialize(SEED).items()}
    opt = torch.optim.AdamW(list(params.values()), lr=.008, weight_decay=.003)
    f, ed, attr, pos, neg, truth = tensors(data)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        _, pair, a, b = predict(f,ed,attr,params,risk,torch)
        loss = objective(a,b,pair,pos,neg,truth)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(),3.,error_if_nonfinite=True)
        opt.step()
    return {k:v.detach().numpy() for k,v in params.items()}


def evaluate(d, p, mode, pooled):
    f, ed, attr, *_ = tensors(d)
    expected = predict(f, ed, attr, {k:torch.from_numpy(x) for k,x in p.items()}, mode=="risk", torch)
    m, pair, a, b = predict(d["f"], d["edges"], d["attrs"], p, mode=="risk")
    for x, y in zip([m, pair, a, b],expected):
        np.testing.assert_allclose(x, y.numpy(), atol=1e-4, rtol=1e-4)
    regrets = []
    for idx,(row,edges,interaction) in enumerate(zip(m,d["edges"],pair)):
        ids = np.arange(len(row))
        opt = select(row,edges,interaction,ids)
        ref = select(expected[0][idx].numpy(),edges,expected[1][idx].numpy(),ids)
        np.testing.assert_array_equal(opt,ref)
        # Common evaluation target: measured pooled unary mass, ignoring pair terms.
        # This is a ranking surrogate, not an estimate of a full map update.
        scores = pooled["m"][idx]
        optimal = np.sort(scores[24:])[-12:].sum()
        regrets.append(float(optimal - scores[opt[24:]].sum()))
    mae = lambda x: float(np.abs(x).mean())
    zero = mae(d["m"])
    return dict(numpy_max_abs=float(abs(expected[0].numpy()-m).max()),
                matched_mae=mae(d["m"]-m), matched_zero=zero,
                mae_over_zero=mae(d["m"]-m)/zero,
                matched_pair_mae=mae(d["interaction"]-pair),
                matched_pair_zero=mae(d["interaction"]), pooled_unary_regret=float(np.mean(regrets)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels",type=Path,default=Path("work/b3/labels"))
    ap.add_argument("--out",type=Path,default=Path("results/b3/models"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True,exist_ok=False)
    audit = {}
    for src,dst in (("bonn","vista"),("vista","bonn")):
        source = read(args.labels/src)
        test = read(args.labels/dst)
        pooled = dataset(test,"pooled")
        for mode in MODES:
            d = dataset(source,mode)
            params = fit(d,mode=="risk")
            name = f"{src}_{mode}"
            meta = dict(mode=mode,trained_on=src,events=len(source),seed=SEED,steps=STEPS,
                        sha256=hashlib.sha256(b"".join(x.tobytes() for x in d.values())).hexdigest())
            weights = {k:v.tolist() for k,v in params.items()}
            row = evaluate(dataset(test,mode),params,mode,pooled)
            with (args.out/(name+".json")).open("x",encoding="utf8") as fp:
                json.dump(dict(**meta,weights=weights),fp,allow_nan=False,separators=(",",":"))
                fp.write("\n")
            audit[name] = dict(**meta,eval_on=dst,**row)
            print(name,row,flush=True)
    (args.out/"audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
