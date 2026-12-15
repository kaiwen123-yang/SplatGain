"""Exploratory frozen-action vetoes. Use map frames only, including pre-integration probes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import FOLDS,room,Tiled,Measurement,support,statistics,digest,MENU
from experiments.s2_fit import SEEDS,rule,choose
from splatgain.footprint import radius,budget
from splatgain.multidepth import MultiDepth
from splatgain.seedmap import SeedMap


def preview(mapper,batch,field,groups,anchor,renderer):
    """Apply the same prospective action to the points already born before each view."""
    estimates = []
    for t,(view,w) in enumerate(batch):
        if t:
            current = {k:v.numpy() for k,v in vars(mapper.field).items()}
            z = renderer(current,groups[:len(current["ids"])],anchor.pose[:3,:3],view)
            estimates.append(statistics(view,anchor,w,z)[1])
        mapper.update(view)
        # S1 stored Windows NumPy float32 log widths. These are immutable at birth.
        # Check for a one-ULP library difference, then use the original bits on born IDs.
        s = mapper.field.log_scale.numpy()
        frozen = field["log_scale"][:len(s)]
        np.testing.assert_array_max_ulp(s,frozen,maxulp=1)
        s[:] = frozen
    for k,v in vars(mapper.field).items():
        np.testing.assert_array_equal(v.numpy(),field[k])
    return np.stack(estimates).sum(0)


def encode(a):
    return "".join(map(str,a))


def generate(n,a,source,renderer):
    rec,_,frames,prefix = room(a.work,n)
    if rec["manifest"]!=source["manifest"]:
        raise ValueError("manifest mismatch")
    with np.load(a.proxy/(n+".npz"),allow_pickle=False) as f:
        x,c = (torch.from_numpy(f[k]) for k in ("features","counts"))
    weight = []
    history = []
    for view in frames:
        m = Measurement(view.time,view.K,view.pose,view.depth)
        weight.append(support(m,history[-3:])[...,-1])
        history.append(m)
    scores = rule(x)
    fallback = choose(scores[...,:5],c).numpy()
    post = x.numpy()[...,6:].reshape(len(x),48,3,6,8).sum(2)
    mapper = SeedMap(max_additions=3072)
    output = []
    for i,((field,g),e) in enumerate(zip(prefix,source["events"],strict=True)):
        if e["cohort_hash"]!=digest(g) or int(c[i].sum())!=e["n"]:
            raise ValueError("different ID allocation")
        batch = [(frames[t],weight[t]) for t in range(3*i,3*i+3)]
        pre = preview(mapper,batch,field,g,batch[-1][0],renderer)
        r = radius(field,g)
        masks = {"r25":r<=.025,"r50":r<=.050,"r75":r<=.075,
                 "post":post[i,:,5,1]<=post[i,:,5,0],
                 "pre":pre[:,5,1]<=pre[:,5,0],
                 "pre_global":np.full(48,pre[:,5,1].sum()<=pre[:,5,0].sum()),
                 "first":np.full(48,i>0)}
        opts = e["choices"]
        paths = {k:opts[k] for k in ("wide","geometry_aligned")}
        for k in ("wide",*(f"{model}_{s}" for model in ("coupled","mlp","cross") for s in SEEDS)):
            p = np.array(list(map(int,opts[k])))
            paths[k] = encode(p)
            for name,mask in masks.items():
                if name!="r25" and k.startswith(("cross","mlp")):
                    continue
                paths[name+"_"+k] = encode(budget(p,mask))
                if name in ("r25","r50","pre"):
                    paths[name+"geo_"+k] = encode(budget(p,mask,fallback[i]))
        report = dict(active={k:int((mask&(c[i].numpy()>0)).sum()) for k,mask in masks.items()},
                      pre=pre[:,5].sum(0).tolist(),post=post[i,:,5].sum(0).tolist(),
                      risks=digest(r),preview=digest(pre))
        output.append(dict(e,choices=paths,report=report))
    print(n,len(output[0]["choices"]),[round(e["report"]["pre"][0]-e["report"]["pre"][1])
                                    for e in output],flush=True)
    return dict(manifest=source["manifest"],events=output)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--proxy",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    raw = a.source.read_bytes()
    s = json.loads(raw)
    if list(MENU)!=s["menu"]:
        p.error("menu mismatch")
    torch.set_num_threads(1)
    renderer = MultiDepth(Tiled("cuda",blur_var=.09/16))
    data = dict(menu=MENU,source=sha256(raw).hexdigest(),
                clips={n:generate(n,a,s["clips"][n],renderer) for n in FOLDS})
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
