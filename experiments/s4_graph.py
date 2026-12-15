"""Current-view occlusion graph and controlled pose-probe changes on fixed cohorts."""
from dataclasses import replace
from pathlib import Path
import argparse
import sys
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import room,Tiled,Measurement,support,statistics,digest
from experiments.s2_inputs import FOLDS,write
from splatgain.multidepth import MultiDepth
from splatgain.occlusion import Occlusion

VARIANTS = ("nominal","x+10mm","x-10mm","yaw+0.5deg","yaw-0.5deg")


def perturb(view,i):
    T = view.pose.copy()
    if i in (1,2):
        T[:3,3] += T[:3,0]*(.01 if i==1 else -.01)
    elif i in (3,4):
        angle = np.deg2rad(.5 if i==3 else -.5)
        c,s = np.cos(angle),np.sin(angle)
        T[:3,:3] = T[:3,:3]@np.array([[c,0,s],[0,1,0],[-s,0,c]])
    elif i!=0:
        raise ValueError("unknown perturbation")
    return replace(view,pose=T)


def generate(n,a,graph,renderer):
    rec,_,frames,prefix = room(a.work,n)
    with np.load(a.proxy/(n+".npz"),allow_pickle=False) as f:
        x,c,ids = f["features"],f["counts"],f["identities"]
        if str(f["manifest"])!=rec["manifest"] or [digest(g) for _,g in prefix]!=ids.tolist():
            raise ValueError("cohort drift")
    samples = [Measurement(f.time,f.K,f.pose,f.depth) for f in frames]
    features,edges,latest,times = [],[],[],[]
    for v,name in enumerate(VARIANTS):
        fs,es,xs = [],[],[]
        for i,(field,g) in enumerate(prefix):
            t = 3*i+2
            anchor = frames[t]
            view = perturb(anchor,v)
            start = perf_counter()
            local,edge = graph(field,g,view,anchor if not a.regroup else None)
            times.append((perf_counter()-start)*1.e3)
            d = renderer(field,g,anchor.pose[:3,:3],view)
            weight = support(Measurement(view.time,view.K,view.pose,view.depth),samples[max(0,t-3):t])[...,-1]
            context,out = statistics(view,anchor,weight,d)
            test = np.column_stack((context,out.reshape(48,-1))).astype(np.float32)
            if v==0:
                np.testing.assert_array_equal(test,x[i,:,2])
            fs.append(local)
            es.append(edge)
            xs.append(test)
        features.append(np.stack(fs))
        edges.append(np.stack(es))
        latest.append(np.stack(xs))
        print(n,name,round(np.median(times),1),flush=True)
    local,edge,query = map(np.stack,(features,edges,latest))
    np.savez(a.folder/(n+".npz"),local=local,edge=edge,latest=query,counts=c,identities=ids,manifest=rec["manifest"])
    drift = []
    for v in range(len(VARIANTS)):
        joint = query[v,...,-6]-query[v,...,-5]
        reference = query[0,...,-6]-query[0,...,-5]
        drift.append(dict(graph_l1=float(abs(edge[v]-edge[0]).sum()/edge[0].sum()),
                          wide_flips=int(np.sum(joint*reference<0)),
                          wide_active=int(np.sum((joint!=0)|(reference!=0)))))
    return dict(manifest=rec["manifest"],hash=digest(local,edge,query),
                edges=edge[0].astype(float).sum((0,1,2)).tolist(),
                diagonal=local[0,:,:,9:11].astype(float).sum((0,1)).tolist(),
                active=int((c>0).sum()),connected=int((edge[0,...,0].sum(-1)>1.e-6).sum()),
                times_ms=times,drift=drift)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--proxy",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--regroup",action="store_true",help="Reassign downstream IDs on the perturbed view")
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    a.folder.mkdir(exist_ok=False,parents=True)
    graph = Occlusion()
    render = MultiDepth(Tiled("cuda",blur_var=.09/16))
    write(a.output,dict(variants=VARIANTS,clips={n:generate(n,a,graph,render) for n in FOLDS}))
