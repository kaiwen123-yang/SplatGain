"""Post-scoring coverage, disagreement and capture by learned selectors. No training output."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"results/s5"


def agreement(x):
    raw,other,ref = np.sign(x).T
    masks = {"raw":(raw,raw!=0),"other":(other,other!=0),
             "agree":(raw,(raw==other)&(raw!=0)),
             "no_opposition":(raw,(raw!=0)&(raw*other>=0))}
    result = {}
    for k,(s,m) in masks.items():
        result[k] = [int(m.sum()),int(np.sum(m&(s*ref<0))),int(np.sum(m&(s*ref>0))),
                     int(np.sum(m&(ref==0))),int(np.abs(x[m,2]).sum())]
    return result


def main(a):
    src = (ROOT/"gate.json").read_bytes()
    fit = json.loads(src)
    ref = json.loads((ROOT/"opportunity.json").read_bytes())["clips"]
    first = json.loads((ROOT/"select.json").read_bytes())["clips"]
    out = {}
    for n,v in ref.items():
        z = np.load(a.folder/(n+".npy"),allow_pickle=False)
        from splatgain.real.sequence import digest
        if digest(z)!=v["hash"]:
            raise ValueError("source drift")
        report = {}
        for j,clock in enumerate(("arrival","final")):
            shared = z[:,j,:,1:,:3].reshape(-1,3)
            capture = {}
            for d in fit["fits"]:
                if d["held"]!=n:
                    continue
                for key,rows in d["selection"].items():
                    tag = d["kind"]+"_"+key
                    for i,(selected,base) in enumerate(zip(rows,first[n][str(d["seed"])]["events"],strict=True)):
                        if len(selected)!=len(base["groups"]["mixed"]) or not set(selected)<=set(base["groups"]["full"]):
                            raise ValueError("different K")
                        actual = np.array(list(map(int,base["actions"])))
                        a0 = z[i,j,:,:,3]
                        value = a0[np.arange(48),actual][selected]
                        regret = a0.max(1)[selected]-value
                        metrics = [len(value),int((regret>0).sum()),int(regret.sum()),
                                   int((value<0).sum()),int(np.maximum(-value,0).sum())]
                        capture[tag] = np.add(capture.get(tag,0),metrics).tolist()
            report[clock] = dict(coverage=agreement(shared),capture=capture)
        out[n] = report
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(dict(gate=sha256(src).hexdigest(),clips=out,
                       order=["votes","opposite","same","reference_zero","reference_abs_mass"],
                       capture_order=["positions","regret_positive","regret","negative","loss"]),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    main(p.parse_args())
