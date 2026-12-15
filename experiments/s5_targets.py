"""Matched arrival vs terminal interventions, retaining the same per-ID birth edit."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s4_targets import FOLDS,room,support,Measurement,MultiDepth,Tiled,digest,write
from splatgain.birth import MENU,witnesses
from splatgain.consensus import consensus


def lift(region,field,final):
    n = len(region)
    if n!=len(field["ids"]) or not np.array_equal(field["ids"],final["ids"][:n]):
        raise ValueError("non-prefix IDs")
    out = np.full(len(final["ids"]),-1,dtype=np.int64)
    out[:n] = region
    return out


def support_set(view,anchor,weight):
    y,x,_ = witnesses(view,anchor)
    return y,x,view.depth[y,x].astype(float),weight[y,x].astype(float)


def measure(project,groups,pairs):
    base = project()["keep"]
    out = np.zeros((48,6,len(pairs),2),float)
    for k in groups:
        d = project(k)
        if not np.array_equal(d["keep"],base):
            raise ValueError("baseline drift")
        for j,(y,x,z,w) in enumerate(pairs):
            a = abs(base[y,x]-z)<=.1
            for i,key in enumerate(MENU[1:]):
                b = abs(d[key][y,x]-z)<=.1
                out[k,i,j] = (w[b&~a].sum(),w[a&~b].sum())
    return out


def run(n,a,renderer):
    rec,_,frames,batches = room(a.work,n)
    with np.load(a.label/(n+".npz"),allow_pickle=False) as fp:
        old = dict(fp)
    lock = json.loads((ROOT/"results/s4/targets.json").read_bytes())["clips"][n]
    if digest(old["events"],old["unknown"],old["seen"])!=lock["hash"] or rec["manifest"]!=str(old["manifest"]):
        raise ValueError("different map labels")
    if old["identities"].tolist()!=[digest(r) for _,r in batches]:
        raise ValueError("different IDs")
    samples = [Measurement(f.time,f.K,f.pose,f.depth) for f in frames]
    weights = [support(v,samples[max(0,i-3):i])[...,-1] for i,v in enumerate(samples)]
    final = batches[-1][0]
    y = np.zeros((len(batches)-1,48,2,2,6,3,2))
    support_sizes = []
    jobs = 0
    for i,(field,region) in enumerate(batches[:-1]):
        j = 3*i+2
        anchor = frames[j]
        ids = np.flatnonzero(old["counts"][i])
        np.testing.assert_array_equal(np.bincount(region[region>=0],minlength=48),old["counts"][i])
        for h,t in enumerate((j+1,j+3)):
            view = frames[t]
            z,counts = consensus(frames,view)
            q = replace(view,depth=z)
            raw = support_set(view,anchor,weights[t])
            multi = support_set(q,anchor,counts/4.)
            support_sizes.append([len(raw[0]),len(multi[0]),int(((z>0)&(view.depth<=0)).sum())])
            sets = [(*raw[:3],np.ones_like(raw[2])),raw,multi]
            for clock,(f,g) in enumerate(((field,region),(final,lift(region,field,final)))):
                render = renderer.prepare(f,g,anchor.pose[:3,:3],view)
                y[i,:,h,clock] = measure(render,ids,sets)
                jobs += len(ids)
            expected = old["events"][i,:,h].reshape(48,6,2,2,3).sum(-1)
            np.testing.assert_allclose(y[i,:,h,0,:,:2,:].astype(np.float32),expected,rtol=2.e-6,atol=1.e-6)
        print(n,i+1,jobs,flush=True)
    data = y.astype(np.float32)
    np.savez(a.folder/(n+".npz"),values=data,identities=old["identities"],counts=old["counts"],
             manifest=rec["manifest"])
    results = {}
    for k,name in enumerate(("raw","joint","consensus")):
        v = y[...,k,0]-y[...,k,1]
        early,end = v.mean(2).transpose(2,0,1,3)
        table = np.bincount((3*(np.sign(early)+1)+np.sign(end)+1).astype(int).ravel(),minlength=9)
        results[name] = dict(sign=table.reshape(3,3).tolist(),arrival=early.sum((0,1)).tolist(),
                             terminal=end.sum((0,1)).tolist(),terminal_harm=np.maximum(-end,0)[early>0].sum().item())
    return dict(hash=digest(data),manifest=rec["manifest"],interventions=jobs,
                support=np.sum(support_sizes,0).tolist(),**results)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    for k in ("label","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    a.folder.mkdir(exist_ok=False,parents=True)
    r = MultiDepth(Tiled("cuda",blur_var=.09/16))
    write(a.output,dict(menu=MENU[1:],clips={n:run(n,a,r) for n in FOLDS}))
