"""Post-run within-lap closure diagnostic. No forced same-place factor or new map selection."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from experiments.v3g_retrieve import load_features
from experiments.v3j_protocol import LAPS,lap
from experiments.v3h_common import read
from experiments.v3e_paired import save
from splatgain.v3_track_pair import pair


def check(features,manifest,work,out):
    hashes={int(r['id']):r['sha'] for r in read(manifest)}
    cv2.setNumThreads(1)
    stats=[]
    for i,(lo,hi) in LAPS.items():
        # Inspect every eligible pair of measured descriptor frames in the two endpoint bands.
        start=list(range(lo,lo+256,8))
        finish=list(range(hi-256,hi,8))
        items={}
        for k in start+finish:
            f,_,value=load_features(features,k)
            if value!=hashes[k] or lap(k)!=i:
                raise ValueError('nonlocal observation')
            items[k]=f
        def probe(job):
            a,b=job
            cv2.setRNGSeed(a*11000+b)
            delta,_=pair(items[a],items[b])
            return (a,b,delta) if delta is not None else None
        with ThreadPoolExecutor(4) as threads:
            pairs=[x for x in threads.map(probe,[(a,b) for a in start for b in finish]) if x]
        for n in LAPS:
            if n==i:
                continue
            for protocol,d in [('A',work),('B',work/'independent')]:
                with np.load(d/'splits'/str(n)/'track.npz') as f:
                    m={k:T for k,T in zip(f['ids'],f['poses'],strict=True) if lap(k)==i}
                positions=np.stack(list(m.values()))[:,:3,3]
                diff=[np.linalg.norm(np.linalg.solve(m[b],m[a]@T)[:3,3]) for a,b,T in pairs]
                r=dict(protocol=protocol,held=n,source_lap=i,observations=len(m),
                       path_m=np.linalg.norm(np.diff(positions,axis=0),axis=1).sum(),
                       endpoint_m=np.linalg.norm(positions[0]-positions[-1]),tested=len(start)*len(finish),
                       accepted=len(pairs),median_disagreement_m=np.median(diff) if diff else '')
                print(i,n,protocol,r['endpoint_m'],len(pairs),r['median_disagreement_m'],flush=True)
                stats.append(r)
    save(out,stats)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('features','manifest','work','out'):
        p.add_argument(k,type=Path)
    check(**vars(p.parse_args()))
