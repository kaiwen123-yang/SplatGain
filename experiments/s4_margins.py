"""Before-veto winner gaps for decisions affected by a same-weight attention intervention."""
import argparse
import json
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_inputs import write,digest


def run(a):
    raw = (ROOT/"results/s4/fits.json").read_bytes()
    decisions = json.loads(raw)
    records = []
    for fit in decisions["fits"]:
        if fit["design"]!="physical":
            continue
        n,s = fit["held"],fit["seed"]
        clip = decisions["clips"][n]
        v = np.load(a.cache/f"{n}_physical_{s}.npy",allow_pickle=False)
        if digest(v)!=fit["forecast"]:
            raise ValueError("wrong forecast")
        with np.load(a.proxy/(n+".npz"),allow_pickle=False) as f:
            if [e["cohort_hash"] for e in clip["events"]]!=f["identities"].tolist():
                raise ValueError("ID mismatch")
            active = f["counts"]>0
        score = v[...,:3].sum(-1)-v[...,3:].sum(-1)
        for i,e in enumerate(clip["events"]):
            x = np.column_stack((np.full(48,.1,dtype=np.float32),score[i]))
            best = x.argmax(-1)
            ordered = np.sort(x,axis=1)
            gap = ordered[:,-1]-ordered[:,-2]
            if e["balance"]<=0:
                best[best==6] = 0
            c = e["choices"]
            for j in np.flatnonzero(active[i]):
                base = c[f"physical_{s}"][j]
                if int(base)!=best[j]:
                    raise ValueError("prediction does not reproduce sealed proposal")
                records.append([gap[j],*(base!=c[f"cut_{k}_{s}"][j] for k in ("wrong","off","self"))])
    z = np.array(records,float)
    out = {}
    for col,route in enumerate(("wrong","off","self"),1):
        selected = z[:,col]>0
        out[route] = dict(changed=int(selected.sum()),median=float(np.median(z[selected,0])),
                          below_005=int(np.sum(selected&(z[:,0]<.05))))
    return dict(source=sha256(raw).hexdigest(),active=len(z),median=float(np.median(z[:,0])),
                below_005=int((z[:,0]<.05).sum()),routes=out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache","proxy","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a = p.parse_args()
    write(a.output,run(a))
