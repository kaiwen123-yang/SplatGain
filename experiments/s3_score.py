"""Replay S3 development decisions. Compare both clocks to the identical S2 control."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_replay import FOLDS,OUT,Tiled,MENU,run


def main(a):
    raw = a.decisions.read_bytes()
    decision = json.loads(raw)
    if set(decision["clips"])!=set(FOLDS) or list(MENU)!=decision["menu"] or a.output.exists():
        raise ValueError("require four-room inputs and a fresh output")
    s2 = json.loads((OUT/"factorial_scores.json").read_bytes())
    order = ["near","correct","far","miss","correct5","gain","harm","edge_net","object_net"]
    data = dict(source=sha256(raw).hexdigest(),order=order,clips={})
    backend = Tiled("cuda")
    for n in FOLDS:
        start = perf_counter()
        result = run(n,a.work,backend,decision["clips"][n])
        for clock in ("arrival","final"):
            for label,v in result[clock].items():
                if label in ("keep","wide","geometry_aligned"):
                    ref = label
                elif label.split("_")[0] in ("mlp","coupled") and label.count("_")==1:
                    ref = label.replace("_","_aligned_")
                else:
                    continue
                target = s2["clips"][n][clock][ref]
                for k in ("code_hash","correct10","total"):
                    if v[k]!=target[k]:
                        raise ValueError((n,label,clock,k))
        data["clips"][n] = result
        print(n,len(result["arrival"]),round(perf_counter()-start,2),flush=True)
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--decisions",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    main(p.parse_args())
