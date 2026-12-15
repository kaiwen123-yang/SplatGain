"""Create features and future-map targets. No query observation is opened here."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s1_hires import KEYS,load_field
from experiments.s2_inputs import OUT,FOLDS,ROOMS,Sequence,digest
from splatgain.tiled import Tiled
from splatgain.birth import regions,apply,statistics,MENU
from splatgain.reliability import Measurement,support


def room(work,name):
    rec = json.loads((OUT/"maps.json").read_bytes())["clips"][name]
    seq = Sequence(work/ROOMS[name]/"sequence.json",1)
    if seq.sha!=rec["manifest"]:
        raise ValueError("wrong room")
    folder = work/"s1/lattice01/fixed3072"/name if name in FOLDS else work/"s2/maps"/name
    with np.load(folder/"final.npz",allow_pickle=False) as fp:
        final = {k:fp[k] for k in KEYS}
    origin = np.array(seq.maps[0]["T_wc"])[:3,3]
    frames = []
    for e,rec0,h in zip(rec["events"],seq.maps,rec["inputs"],strict=True):
        f = seq._read(rec0,False)
        z = np.rint(np.where((f.depth>=.12)&(f.depth<=8.),f.depth,0)*1000).astype(np.uint16)
        rgb = np.rint(f.rgb*255).astype(np.uint8)
        T = f.pose.copy()
        T[:3,3] = origin+rec["factor"]*(T[:3,3]-origin)
        if f.uid!=e["uid"] or digest(rgb,z,f.K,T)!=h:
            raise ValueError("input mismatch")
        K = f.K.copy()
        K[:2,2] -= 1.
        K[:2] /= 4.
        frames.append(replace(f,pose=T,K=K,rgb=f.rgb[1::4,1::4],
                              depth=z[1::4,1::4].astype(np.float32)/1000))
    prefix = []
    for n in range(3,len(frames)+1,3):
        field = load_field(folder,final,rec["events"][n-1],n if n<len(frames) else None)
        start = 0 if n==3 else rec["events"][n-4]["points"]
        ids = regions(field,start,frames[n-1])
        prefix.append((field,ids))
    return rec,seq,frames,prefix


def generate(name,work,backend):
    rec,_,frames,prefix = room(work,name)
    sample = [Measurement(f.time,f.K,f.pose,f.depth) for f in frames]
    weights = [support(v,sample[max(0,i-3):i])[...,-1] for i,v in enumerate(sample)]
    x,y,counts,hashes = [],[],[],[]
    timing = np.zeros(2)
    for i,(field,region) in enumerate(prefix):
        j = 3*i+2
        counts.append(np.bincount(region[region>=0],minlength=48))
        hashes.append(digest(region))
        anchor = frames[j]
        trials = {k:apply(field,np.where(region>=0,index,0),anchor.pose[:3,:3]) for index,k in enumerate(MENU)}
        def summarize(n):
            v = frames[n]
            start = perf_counter()
            depths = {k:backend(a,v.K,v.pose,v.size)[0][...,5].copy() for k,a in trials.items()}
            s = statistics(v,anchor,weights[n],depths)
            timing[int(n>j)] += perf_counter()-start
            return s
        history = []
        for n in (j-2,j-1,j):
            context,signals = summarize(n)
            history.append(np.column_stack((context,signals.reshape(48,-1))))
        x.append(np.stack(history,1))
        if j+3<len(frames) and name in FOLDS:
            y.append(np.stack([summarize(n)[1][...,:4] for n in (j+1,j+3)],1))
    batch = dict(features=np.array(x,np.float32),counts=np.array(counts),identities=np.array(hashes),
                 manifest=rec["manifest"],time_s=timing)
    if y:
        batch.update(targets=np.array(y,np.float32))
    return batch


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = p.parse_args()
    args.folder.mkdir(exist_ok=False,parents=True)
    backend = Tiled(args.device)
    for name in (*FOLDS,"meeting","office"):
        x = generate(name,args.work,backend)
        np.savez(args.folder/(name+".npz"),**x)
        print(name,x["features"].shape,x["time_s"],flush=True)
