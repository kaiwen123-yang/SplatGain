"""Supplementary long-link fit. Never read a reference pose or withheld observation."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3g_retrieve import load_features
from experiments.v3g_graph import refit
from splatgain.v3_track_pair import pair
from splatgain.v3_track_loop import similarity
from splatgain.v3i_fusion import pose_cost


def run(cache,manifest,initial,prior,out):
    cv2.setNumThreads(1)
    with manifest.open() as f:
        registered={int(r['id']):r['sha'] for r in csv.DictReader(f)}
    with np.load(initial) as z:
        ids,init=z['ids'],z['poses']
    with np.load(prior) as z:
        if not np.array_equal(ids,z['ids']):
            raise ValueError('different camera set')
        base=z['poses']
    if (ids%8==4).any() or len(ids)!=8923:
        raise ValueError('wrong poses')
    keys=ids[ids%8==0]
    origins=init[ids%8==0]
    desc=[]
    for k in keys:
        features,thumb,digest=load_features(cache,k)
        if digest!=registered[k]:
            raise ValueError('input mismatch')
        desc.append(features)

    def probe(a):
        f=desc[a]
        if f is None:
            return []
        distance=pose_cost(origins[:a],origins[a])
        idx=np.flatnonzero((keys[a]-keys[:a]>1280)&(distance<16.))
        nearby=idx[np.argsort(distance[idx],kind='stable')[:24]]
        ranked=sorted([(similarity(f.orb,desc[j].orb),int(j)) for j in nearby
                       if desc[j] is not None],reverse=True)
        votes=[]
        for score,j in ranked[:8]:
            if score<8:
                break
            cv2.setRNGSeed(int(keys[a]*11000+keys[j]))
            link,info=pair(desc[j],f)
            if link is None:
                continue
            e=np.linalg.solve(origins[a],origins[j]@link)
            if np.linalg.norm(e[:3,3])>4 or Rotation.from_matrix(e[:3,:3]).magnitude()>.65:
                continue
            votes.append((int(info['inliers']),int(keys[j]),int(keys[a]),link))
        if not votes:
            return []
        # At most one new edge per older traversal neighborhood.
        unique=[]
        for vote in sorted(votes,key=lambda x:-x[0]):
            if all(abs(vote[1]-v[1])>1280 for v in unique):
                unique.append(vote)
        return unique

    with ThreadPoolExecutor(5) as pool:
        links=[x for batch in pool.map(probe,range(len(keys))) for x in batch]
    if not links:
        raise ValueError('no measurements')
    records=[(j,i,T) for _,j,i,T in links]
    path,updates,cost=refit((ids,base,records,'warm'))
    out.mkdir(exist_ok=False)
    np.savez(out/'graph.npz',ids=ids,poses=path)
    info=dict(poses=len(ids),attempts=len(keys),edges=len(records),updates=updates,
              cost=cost,end_m=float(np.linalg.norm(path[0,:3,3]-path[-1,:3,3])))
    np.savez(out/'edges.npz',ij=np.array([(i,j) for j,i,_ in records]),T=np.stack([T for j,i,T in records]))
    (out/'sealed.json').write_text(json.dumps(info))
    print(info,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    for k in ('cache','manifest','initial','prior','out'):
        ap.add_argument(k,type=Path)
    run(**vars(ap.parse_args()))
