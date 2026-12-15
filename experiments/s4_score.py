"""Full-size paired replay of already sealed decisions. One process per assigned room."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_replay import FOLDS,MENU,Tiled,run


def score(job):
    n,record,work,cache = job
    result = run(n,work,Tiled("cuda"),record)
    prior = json.loads((ROOT/"results/s3/balance_scores.json").read_bytes())["clips"][n]
    for clock in ("arrival","final"):
        for k in prior[clock].keys()&result[clock].keys():
            x,y = result[clock][k],prior[clock][k]
            if any(x[t]!=y[t] for t in ("correct10","code_hash","total")):
                raise ValueError((n,k,"changed baseline"))
    with (cache/(n+".json")).open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
    print(n,len(result["arrival"]),"complete",flush=True)
    return n,result


def main(a):
    raw = a.source.read_bytes()
    x = json.loads(raw)
    if list(MENU)!=x["menu"] or set(x["clips"])!=set(FOLDS) or a.output.exists():
        raise ValueError("bad menu, source or output path")
    a.cache.mkdir(exist_ok=False,parents=True)
    jobs = [(n,x["clips"][n],a.work,a.cache) for n in FOLDS]
    with ProcessPoolExecutor(a.workers) as pool:
        clips = dict(pool.map(score,jobs))
    order = ["near","correct","far","miss","correct5","gain","harm","edge_net","object_net"]
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(dict(source=sha256(raw).hexdigest(),order=order,clips=clips),f,
                  allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    main(p.parse_args())
