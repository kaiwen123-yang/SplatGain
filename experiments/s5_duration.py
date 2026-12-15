"""Frozen decision replay. Remove only historical expansion when its causal lifetime ends."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_replay import FOLDS,plans,zones,counts,Tiled,query_pose,apply,room
from experiments.s5_select import S5,save_json,SEEDS
from splatgain.seedmap import SeedMap
from splatgain.expiry import active_codes

RULES = ("always","age1","age2","age3","seen","seen2","both")


def clocks(frames,prefix):
    mapper = SeedMap(max_additions=3072)
    start = 0
    index = np.zeros(len(prefix[-1][1]),int)
    count = np.zeros_like(index)
    history = []
    for i,(field,g) in enumerate(prefix):
        for v in frames[3*i:3*i+3]:
            mapper.update(v)
        n = len(g)
        for k,values in vars(mapper.field).items():
            if k=="log_scale":
                np.testing.assert_array_max_ulp(values.numpy(),field[k],maxulp=1)
            else:
                np.testing.assert_array_equal(values.numpy(),field[k])
        index[start:n] = i
        count[start:n] = mapper.counts[start:n]
        history.append((i-index[:n],mapper.counts-count[:n]))
        start = n
    return history


def run(task):
    n,a,record = task
    torch.set_num_threads(1)
    primary = json.loads((S5/"scores.json").read_bytes())["clips"][n]
    rec,seq,frames,prefix = room(a.work,n)
    if not rec["manifest"]==record["manifest"]==primary["manifest"]:
        raise ValueError("manifest mismatch")
    picks = {f"{k}_{s}" for k in ("base","attention","mlp","switch_mlp_mean") for s in SEEDS}
    e = [dict(row,choices={k:row["choices"][k] for k in picks}) for row in record["events"]]
    axes,codes,_ = plans(prefix,frames,e)
    history = clocks(frames,prefix)
    backend = Tiled("cuda")
    out = dict(manifest=rec["manifest"],eligible=[int((v[1]>0).sum()) for v in history])
    queries = seq.scoring()
    for clock in ("arrival","final"):
        by_method = {}
        for i,q in enumerate(queries):
            if sum(f.time<q.time for f in frames)!=3*i+3:
                raise ValueError("timing")
            j = i if clock=="arrival" else -1
            field = prefix[j][0]
            age,extra = history[j]
            size = len(age)
            z = zones(q)
            pose = query_pose(q,rec,seq)
            old = None
            memo = {}
            for k,c in codes.items():
                for rule in (("always",) if k=="keep" else RULES):
                    code = active_codes(c[:size],age,extra,rule)
                    token = code.tobytes()
                    if token not in memo:
                        image = backend(apply(field,code,axes[:size]),q.K,pose,q.size)[0]
                        states,stats,sse = counts(image,q,z,old)
                        if k=="keep":
                            old = states
                        memo[token] = stats,sse
                    key = k if rule=="always" else rule+"_"+k
                    if rule=="always" and int(memo[token][0][1])!=primary[clock][k]["correct10"][i]:
                        raise ValueError("persistent control drift")
                    by_method.setdefault(key,[]).append((*memo[token],int(np.sum(c[:size]!=code))))
        out[clock] = {}
        for k,rows in by_method.items():
            t = np.stack([v[0] for v in rows])
            mse = sum(v[1] for v in rows)/sum(q.rgb.size for q in queries)
            out[clock][k] = dict(total=t.sum(0).tolist(),correct10=t[:,1].tolist(),
               psnr_db=float(-10*np.log10(mse)),inactive=[v[2] for v in rows])
        print(n,clock,len(by_method),flush=True)
    for k,v in out["arrival"].items():
        if v["correct10"][-1]!=out["final"][k]["correct10"][-1]:
            raise ValueError("final state mismatch")
    save_json(a.folder/(n+".json"),out)
    return n,out


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    if a.output.exists():
        p.error("fresh output required")
    raw = (S5/"fits.json").read_bytes()
    records = json.loads(raw)["clips"]
    if json.loads((S5/"scores.json").read_bytes())["source"]!=sha256(raw).hexdigest():
        raise ValueError("wrong locked source")
    with ProcessPoolExecutor(a.workers) as pool:
        clips = dict(pool.map(run,[(n,a,records[n]) for n in FOLDS]))
    save_json(a.output,dict(source=sha256(raw).hexdigest(),rules=RULES,clips=clips))
