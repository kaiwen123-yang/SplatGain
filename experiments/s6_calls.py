"""Measure actual local-to-expert swaps with other local actions frozen. No query file is read."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import replace
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s6_expert import S6,S5,ALL,SEEDS,FOLDS,inputs,tag,save_json,digest
from experiments.s5_targets import room,Tiled,MultiDepth,lift,support_set,consensus,Measurement,support
from splatgain.birth import MENU,assignment,apply


def protect(policy,radius,last=False):
    out = policy.copy()
    out[(radius>.05)|((radius>.025)&(out!=6))] = 0
    if last:
        out[radius>.025] = 0
    return out


def encode(rows):
    return np.array([list(map(int,row)) for row in rows])


def episode(n,held,s,a,obs,experts,inner):
    train = tuple(k for k in FOLDS if k not in (n,held))
    key = f"{held}_{n}_{s}"
    baseline = np.load(a.oof/(key+".npy"),allow_pickle=False)
    if set(inner[key]["train"])!=set(train) or digest(baseline)!=inner[key]["prediction"]:
        raise ValueError("different local training")
    net = baseline[...,0]-baseline[...,1]
    first = np.concatenate((np.full_like(net[...,:1],.1),net),-1).argmax(-1)
    first[obs["c"]==0] = 0
    proposals = [first]
    for mode in ("attention","mlp"):
        model = experts[tag(train,s,mode)]
        if set(model["train"])!=set(train):
            raise ValueError("different expert training")
        proposals.append(encode(model["outputs"][n]["choices"]["normal"]))
    return key,np.stack(proposals)


def maps_for(batches,frames,local,r):
    sizes = [len(g) for _,g in batches]
    codes = np.zeros(sizes[-1],int)
    axis = np.zeros((sizes[-1],3,3))
    states = []
    start = 0
    for j,((f,g),v) in enumerate(zip(batches,local,strict=True)):
        end = sizes[j]
        axis[start:end] = frames[3*j+2].pose[:3,:3]
        states.append(apply(f,codes[:end],axis[:end]))
        codes[start:end] = assignment(g,protect(v,r[j],j!=len(batches)-1))[start:end]
        start = end
    return states,codes,axis


def run(task):
    a,n = task
    rec,_,frames,batches = room(a.work,n)
    obs,_ = inputs(a,n)
    if rec["manifest"]!=str(obs["manifest"]) or obs["ids"].tolist()!=[digest(g) for _,g in batches]:
        raise ValueError("candidate drift")
    experts = {v["key"]:v for v in json.loads((S6/"experts.json").read_bytes())["fits"]}
    inner = {v["tag"]:v for v in json.loads((S5/"oof.json").read_bytes())["episodes"]}
    samples = [Measurement(v.time,v.K,v.pose,v.depth) for v in frames]
    w = [support(v,samples[max(0,i-3):i])[...,-1] for i,v in enumerate(samples)]
    other = [consensus(frames,f) for f in frames]
    renderer = MultiDepth(Tiled("cuda",blur_var=.09/16))
    result = {}
    for held in ALL:
        if held==n:
            continue
        for s in SEEDS:
            key,p = episode(n,held,s,a,obs,experts,inner)
            states,terminal,axis = maps_for(batches,frames,p[0],obs["r"])
            final = batches[-1][0]
            delta = np.zeros((len(batches)-1,48,2,2,3))
            swaps = np.zeros(delta.shape[:-1],bool)
            checks = 0
            for i,(field,reg) in enumerate(batches[:-1]):
                j = 3*i+2
                anchor = frames[j]
                for clock in range(2):
                    codes = np.stack([protect(v[i],obs["r"][i],clock==1) for v in p])
                    change = codes[1:]!=codes[0]
                    swaps[i,:,:,clock] = change.T
                    groups = np.flatnonzero(change.any(0))
                    if not len(groups):
                        continue
                    if clock:
                        g = lift(reg,field,final)
                        f = apply(final,np.where(g>=0,0,terminal),axis)
                    else:
                        g,f = reg,states[i]
                    for t in (j+1,j+3):
                        v = frames[t]
                        z,c = other[t]
                        r = support_set(v,anchor,w[t])
                        pairs = [(*r[:3],np.ones_like(r[2])),r,support_set(replace(v,depth=z),anchor,c/4.)]
                        projected = renderer.prepare(f,g,anchor.pose[:3,:3],v)
                        original = projected(background=codes[0])["keep"]
                        for k in groups:
                            maps = projected(k,background=codes[0])
                            if not np.array_equal(original,maps[MENU[codes[0,k]]]):
                                raise ValueError("conditional baseline drift")
                            checks += 1
                            for m in np.flatnonzero(change[:,k]):
                                chosen = maps[MENU[codes[m+1,k]]]
                                for col,(y,x,d,weight) in enumerate(pairs):
                                    win = (abs(chosen[y,x]-d)<=.1).astype(np.int8)-(abs(original[y,x]-d)<=.1)
                                    delta[i,k,m,clock,col] += .5*np.sum(win*weight)
            delta = delta.astype(np.float32)
            np.savez(a.folder/(key+".npz"),changes=delta,swaps=swaps,actions=p)
            result[key] = dict(hash=digest(delta,swaps,p),checks=checks,
                changes=swaps.sum((0,1)).tolist(),net=delta.astype(float).sum((0,1)).tolist(),
                positive=(delta>0).sum((0,1)).tolist(),negative=(delta<0).sum((0,1)).tolist())
            print(key,checks,flush=True)
    return result


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    for k in ("inputs","probe","oof","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        docs = list(pool.map(run,[(a,n) for n in FOLDS]))
    save_json(a.output,dict(episodes={k:v for d in docs for k,v in d.items()}))
