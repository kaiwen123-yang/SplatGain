"""Generate cross-lap PnP edges pairwise, without odometry, an extrinsic pose or a third lap."""
from concurrent.futures import ThreadPoolExecutor
from argparse import ArgumentParser
from pathlib import Path
import cv2
import numpy as np
from experiments.v3j_protocol import LAPS
from experiments.v3g_retrieve import load_features
from experiments.v3h_common import read
from splatgain.v3_track_loop import similarity
from splatgain.v3_track_pair import pair


def compute(features,manifest,folder):
    cv2.setNumThreads(1)
    hashes={int(r['id']):r['sha'] for r in read(manifest)}
    folder.mkdir(parents=True,exist_ok=True)
    for a,b in [(1,2),(1,3),(2,3)]:
        tag=folder/f'links{a}{b}.npz'
        if tag.exists():
            continue
        ids=[list(range(*LAPS[n],8)) for n in (a,b)]
        f,t={},{}
        def load(i):
            feature,thumb,digest=load_features(features,i)
            if hashes[i]!=digest:
                raise ValueError('feature mismatch')
            return i,feature,thumb
        with ThreadPoolExecutor(4) as pool:
            for i,feature,thumb in pool.map(load,ids[0]+ids[1]):
                f[i],t[i]=feature,thumb
        def probe(key):
            i,bank=key
            if f[i] is None:
                return None
            shortlist=sorted((j for j in bank if f[j] is not None),key=lambda j:-float(t[i]@t[j]))[:24]
            ranked=sorted([(similarity(f[i].orb,f[j].orb),j) for j in shortlist],reverse=True)
            hits=[]
            for score,j in ranked[:6]:
                if score<8:
                    break
                x,y=sorted((i,j))
                cv2.setRNGSeed(x*11000+y)
                link,info=pair(f[x],f[y])
                if link is not None:
                    hits.append((info['inliers'],x,y,link))
            return max(hits,key=lambda v:v[0]) if hits else None
        with ThreadPoolExecutor(5) as pool:
            jobs=[(i,ids[1-d]) for d in (0,1) for i in ids[d]]
            found=[h for h in pool.map(probe,jobs) if h is not None]
        links={(x,y):(s,T) for s,x,y,T in found}
        if not links:
            raise ValueError('no cross-lap match')
        np.savez(tag,ij=list(links),votes=[s for s,_ in links.values()],T=[T for _,T in links.values()])
        print(a,b,len(links),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('features','manifest','folder'):
        p.add_argument(k,type=Path)
    compute(**vars(p.parse_args()))
