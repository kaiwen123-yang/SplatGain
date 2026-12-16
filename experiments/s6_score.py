"""Replay frozen actions and per-cohort stopping times with unmodified identity and centres."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_replay import FOLDS,room,Tiled,apply,counts,zones,query_pose
from experiments.s6_decisions import S6,SEEDS,load,save_json,digest,parameters


def survival(v,x,kind,r):
    # End indices are exclusive. The first nonpositive decision is absorbing.
    size = len(x)
    alive = np.ones((size,48),int)*size
    if kind=="permanent":
        return alive
    if kind in ("one","tier"):
        return np.where((r>.025) if kind=="tier" else np.ones_like(r,bool),
                        np.arange(size)[:,None]+1,alive)
    model = v["learned" if kind=="outer" else kind]
    with torch.no_grad():
        h = model(torch.from_numpy(x))[0].numpy()
    if not np.isfinite(h).all():
        raise ValueError("nonfinite life value")
    for i in range(size):
        for age in range(1,size-i):
            stop = h[i,:,age]<=0
            if kind=="outer":
                stop &= r[i]>.025
            alive[i,stop] = np.minimum(alive[i,stop],i+age)
    return alive


def trajectories(a,n,batches,frames,docs):
    with np.load(a.ages/(n+".npz"),allow_pickle=False) as z:
        x = z["x"]
        if digest(x,z["y"],z["present"])!=json.loads((S6/"ages.json").read_bytes())["clips"][n]["hash"]:
            raise ValueError("wrong age states")
    with np.load(a.inputs/(n+".npz"),allow_pickle=False) as f:
        r = f["r"]
        if digest(f["x"],f["t"],f["c"],r)!=json.loads((ROOT/"results/s5/inputs.json").read_bytes())["clips"][n]["hash"]:
            raise ValueError("input drift")
    total = len(batches[-1][1])
    keys = np.full(total,-1,int)
    axes = np.zeros((total,3,3))
    for i,(f,g) in enumerate(batches):
        idx = np.flatnonzero(g>=0)
        if (keys[idx]>=0).any() or not np.array_equal(f["ids"],np.arange(len(g))):
            raise ValueError("nonunique membership")
        keys[idx] = 48*i+g[idx]
        axes[idx] = frames[3*i+2].pose[:3,:3]
    paths = {"keep":(np.zeros(total,np.int8),np.full(total,len(batches),np.int16))}
    for s in SEEDS:
        models = load(a,n,s)
        lifetimes = {}
        for doc in docs:
            events = doc["clips"][n][str(s)]["events"]
            if [e["cohort_hash"] for e in events]!=[digest(g) for _,g in batches]:
                raise ValueError("wrong map")
            for name,(choice,life) in doc["arms"].items():
                tag = name+"_"+str(s)
                if tag in paths:
                    raise ValueError("duplicate branch")
                if life not in lifetimes:
                    lifetimes[life] = survival(models["values"],x,life,r)
                proposals = events if choice in events[0]["proposals"] else docs[0]["clips"][n][str(s)]["events"]
                c = np.array([list(map(int,e["proposals"][choice])) for e in proposals],np.int8)
                code = np.append(c,np.int8(0))[keys]
                expires = np.append(lifetimes[life],len(batches))[keys]
                paths[tag] = code,np.where(code==6,expires,len(batches)).astype(np.int16)
    return axes,paths


def run(task):
    a,n = task
    torch.set_num_threads(1)
    docs = [json.loads((S6/(k+".json")).read_bytes()) for k in ("decisions","extra")]
    for doc in docs:
        for k,h in doc["source"].items():
            if sha256((S6/(k+".json")).read_bytes()).hexdigest()!=h:
                raise ValueError("decision lock")
    rec,seq,frames,batches = room(a.work,n)
    axes,paths = trajectories(a,n,batches,frames,docs)
    backend = Tiled("cuda")
    queries = seq.scoring()
    result = dict(manifest=seq.sha,touched={k:int((v[0]>0).sum()) for k,v in paths.items()})
    for clock in ("arrival","final"):
        per = {k:[] for k in paths}
        for i,q in enumerate(queries):
            if sum(v.time<q.time for v in frames)!=3*i+3:
                raise ValueError("query time")
            j = i if clock=="arrival" else len(batches)-1
            field = batches[j][0]
            length = len(field["ids"])
            zone = zones(q)
            pose = query_pose(q,rec,seq)
            memo,old = {},None
            for k,(all_c,end) in paths.items():
                c = np.where(end[:length]>j,all_c[:length],np.int8(0))
                key = c.tobytes()
                if key not in memo:
                    f = apply(field,c,axes[:length])
                    im = backend(f,q.K,pose,q.size)[0]
                    state,stats,sse = counts(im,q,zone,old)
                    if k=="keep":
                        old = state
                    memo[key] = stats,sse
                per[k].append((*memo[key],int(np.sum(end[:length]<=j))))
        out = {}
        for k,v in per.items():
            arr = np.stack([row[0] for row in v])
            mse = sum(row[1] for row in v)/sum(q.rgb.size for q in queries)
            out[k] = dict(total=arr.sum(0).tolist(),correct10=arr[:,1].tolist(),
                          retired=[row[2] for row in v],psnr_db=float(-10*np.log10(mse)))
        result[clock] = out
        print(n,clock,len(out),flush=True)
    old = json.loads((ROOT/"results/s5/scores.json").read_bytes())["clips"][n]
    for clock in ("arrival","final"):
        if old[clock]["keep"]["total"]!=result[clock]["keep"]["total"]:
            raise ValueError("keep mismatch")
    for k in paths:
        if result["arrival"][k]["correct10"][-1]!=result["final"][k]["correct10"][-1]:
            raise ValueError("clock mismatch")
    save_json(a.folder/(n+".json"),result)
    return n,result


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    parameters(p)
    for k in ("inputs","ages","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        clips = dict(pool.map(run,[(a,n) for n in FOLDS]))
    source = {k:sha256((S6/(k+".json")).read_bytes()).hexdigest() for k in ("decisions","extra")}
    save_json(a.output,dict(source=source,clips=clips))
