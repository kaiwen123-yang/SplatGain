"""Single-region interventions on the same map-frame rays as the S2 proxy."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import FOLDS,room,Tiled,Measurement,support,statistics,digest,MENU
from experiments.s2_inputs import write
from splatgain.multidepth import MultiDepth
from splatgain.birth import COUNT,witnesses


def measure(render,view,anchor,weight,groups):
    full = render()
    ctx,proxy = statistics(view,anchor,weight,full)
    y,x,owner = witnesses(view,anchor)
    ref = view.depth[y,x].astype(float)
    w = weight[y,x].astype(float)
    def states(z):
        # Same predicates as birth.statistics, including the tolerance endpoints.
        return np.abs(z-ref)<=.1, (z<ref-.1)&(z>0), z<=0
    base = full["keep"][y,x]
    good,near,miss = states(base)
    exact = np.zeros_like(proxy)
    outside = np.zeros((COUNT,6,2),int)
    for k in groups:
        d = render(k)
        if not np.array_equal(d["keep"],full["keep"]):
            raise ValueError("baseline drift")
        for a,act in enumerate(MENU[1:]):
            g,t,m = states(d[act][y,x])
            win,loss = g&~good,good&~g
            exact[k,a] = (win.sum(),loss.sum(),w[win].sum(),w[loss].sum(),
                          (near&~t).sum(),(t&~near).sum(),(miss&~m).sum(),(m&~miss).sum())
            outside[k,a] = (np.count_nonzero(win&(owner!=k)),np.count_nonzero(loss&(owner!=k)))
    return np.column_stack((ctx,exact.reshape(COUNT,-1))),proxy,exact,outside


def compare(proxy,exact,outside):
    out = {}
    for label,i in [("raw",0),("joint",2)]:
        p,x = (v[...,i]-v[...,i+1] for v in (proxy,exact))
        # Per view, region and action. Sum over views only after taking absolute values.
        table = np.bincount((3*(np.sign(p)+1)+np.sign(x)+1).astype(int).ravel(),minlength=9)
        out[label] = dict(sign=table.reshape(3,3).tolist(),
            proxy=p.sum((0,1)).tolist(),isolated=x.sum((0,1)).tolist(),
            l1=np.abs(p-x).sum((0,1)).tolist(),interaction_l1=np.abs((p-x).sum(1)).sum(0).tolist(),
            isolated_mass=(exact[...,i]+exact[...,i+1]).sum((0,1)).tolist())
    out["off_owner"] = outside.sum((0,1)).tolist()
    return out


def run(name,work,source,folder,renderer):
    rec,_,frames,prefix = room(work,name)
    with np.load(source/(name+".npz"),allow_pickle=False) as f:
        old = dict(f)
    if str(old["manifest"])!=rec["manifest"] or old["identities"].tolist()!=[digest(r) for _,r in prefix]:
        raise ValueError("candidate drift")
    samples = [Measurement(f.time,f.K,f.pose,f.depth) for f in frames]
    weights = [support(v,samples[max(0,i-3):i])[...,-1] for i,v in enumerate(samples)]
    rows = {"history":[],"future":[]}
    x,y,interventions = [],[],0
    start = perf_counter()
    for i,(field,region) in enumerate(prefix):
        j = 3*i+2
        anchor = frames[j]
        groups = np.flatnonzero(old["counts"][i])
        np.testing.assert_array_equal(old["counts"][i],np.bincount(region[region>=0],minlength=COUNT))
        history,labels = [],[]
        for n in (j-2,j-1,j,*((j+1,j+3) if j+3<len(frames) else ())):
            view = frames[n]
            project = renderer.prepare(field,region,anchor.pose[:3,:3],view)
            feat,p,e,out = measure(project,view,anchor,weights[n],groups)
            interventions += len(groups)
            if n<=j:
                ref = np.column_stack((feat[:,:6],p.reshape(COUNT,-1))).astype(np.float32)
                np.testing.assert_array_equal(ref,old["features"][i,:,n-j+2])
                history.append(feat)
            else:
                np.testing.assert_array_equal(p[...,:4].astype(np.float32),old["targets"][i,:,int(n==j+3)])
                labels.append(e[...,:4])
            rows["future" if n>j else "history"].append((p,e,out))
        x.append(np.stack(history,1))
        if labels:
            y.append(np.stack(labels,1))
        print(name,i+1,interventions,round(perf_counter()-start,2),flush=True)
    new = dict(features=np.array(x,np.float32),targets=np.array(y,np.float32),
               **{k:old[k] for k in ("counts","manifest","identities")})
    np.savez(folder/(name+".npz"),**new)
    return dict(interventions=interventions,hashes={k:digest(v) for k,v in new.items() if k!="manifest"},
                **{k:compare(*(np.stack(t) for t in zip(*v))) for k,v in rows.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    a.folder.mkdir(exist_ok=False,parents=True)
    r = MultiDepth(Tiled("cuda",blur_var=.09/16))
    write(a.output,dict(menu=MENU[1:],clips={k:run(k,a.work,a.source,a.folder,r) for k in FOLDS}))
