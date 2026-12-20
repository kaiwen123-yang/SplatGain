"""Offline, reversible source ledger. This stage cannot read evaluation images."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os

import cv2
import numpy as np

from splatgain.v3i_fusion import revise,pose_cost
from experiments.v3h_inputs import writes


def groups(keys,poses):
    """Own three sensor frames, adjacent anchors, and at most two distant revisits."""
    anchors=np.asarray([k for k in keys if k%8==3])
    cams=np.stack([poses[k] for k in anchors])
    selected=set(keys)
    for k,T in zip(anchors,cams,strict=True):
        group=[int(i) for i in (k,k-3,k+3,k-8,k+8) if i in selected]
        distance=pose_cost(cams,T)
        candidates=np.argsort(np.where(abs(anchors-k)>1280,distance,np.inf),kind='stable')[:2]
        for i in candidates:
            if abs(anchors[i]-k)>1280 and distance[i]<2.5**2:
                group.append(int(anchors[i]))
        yield group


def run(sensors,frames,prior,track,out,workers,*,fold=None):
    import lz4.frame
    cv2.setNumThreads(1)
    with (sensors/'list.csv').open() as f:
        manifest=list(csv.DictReader(f))
    if fold is None:
        ordered=writes(manifest)
    else:
        from experiments.v3j_protocol import keep,verify
        ordered=keep(fold)
        if verify(sensors)[0]['fold']!=fold or frames.resolve()!=(sensors/'frames').resolve():
            raise ValueError('invalid partition')
    hashes={int(r['id']):r['sha'] for r in manifest if int(r['map'])}
    digest=hashlib.sha256((sensors/'list.csv').read_bytes()).hexdigest()
    if (frames/'sealed').read_text().strip()!=digest:
        raise ValueError('cache mismatch')
    K=np.load(sensors/'K.npy')
    def load(p):
        with np.load(p) as d:
            keys=d['ids']
            wrong=(len(keys)!=8923 if fold is None else not np.array_equal(keys,ordered))
            if wrong or (keys%8==4).any() or np.any(np.diff(keys)<=0):
                raise ValueError('invalid camera sequence')
            return dict(zip(keys,d['poses'],strict=True))
    a,b=load(prior),load(track)
    if set(a)!=set(b) or not set(ordered)<=set(b):
        raise ValueError('changed camera coverage')
    queue=list(groups(ordered,b))
    if len(queue)!=(1276 if fold is None else len(ordered)//3) or {j for g in queue for j in g}!=set(ordered):
        raise ValueError('dropped writes')
    out.mkdir(exist_ok=False,parents=True)
    @lru_cache(maxsize=80)
    def get(i):
        packet=lz4.frame.decompress((frames/str(i)).read_bytes())
        if hashlib.sha256(packet).hexdigest()!=hashes[i]:
            raise ValueError('measurement mismatch')
        return (np.frombuffer(packet,'u1',count=480*640*3).reshape(480,640,3),
                np.frombuffer(packet,'<u2',offset=480*640*3).reshape(480,640))
    def build(ids):
        k=ids[0]
        observations=[get(i) for i in ids]
        depth=observations[0][1]
        y,x=np.nonzero(depth[1::4,1::4])
        uv=np.column_stack((x*4+1,y*4+1)).astype('i4')
        initial,stale,final,flags,conflicts=revise(ids,observations,a,b,K,uv)
        before=initial.check()[0]
        moved=stale.check()[0]
        after,count,total=final.check()
        back,nback,_=final.rollback(k,np.arange(len(after)))
        # Confirm canonical refolding, including reinstatement after withdrawal.
        if not np.array_equal(after,final.fuse(np.ones_like(final.weight,dtype=bool))[0]):
            raise ValueError('restore mismatch')
        if np.any(nback!=count-1):
            raise ValueError('wrong support after revocation')
        far=(np.abs(final.ids-k)>1280)
        np.savez(out/f'{k}.npz',ids=final.ids,pixels=final.pixels,weight=final.weight,
                 values=final.values,old_pixels=initial.pixels,old_weights=initial.weight,
                 old=before,stale=moved,conflict=conflicts,flags=flags,T=b[k],K=K)
        return dict(anchor=k,sources=len(ids),points=len(uv),multi=int((count>=2).sum()),
                    multi3=int((count>=3).sum()),cross=int((final.weight[far]>0).any(0).sum()),
                    old=int(((flags&1)>0).sum()),rejected=int(((flags&2)>0).sum()),
                    reassigned=int(((flags&4)>0).sum()),accepted_new=int(((flags&8)>0).sum()),
                    conflict=int((conflicts>0).sum()),changed=int((np.linalg.norm(after[:,:3]-before[:,:3],axis=1)>.001).sum()),
                    unsupported=int((nback==0).sum()))
    results=[]
    with ThreadPoolExecutor(workers) as pool:
        for j,r in enumerate(pool.map(build,queue)):
            results.append(r)
            if not j%100:
                print('ledger',j,sum(x['points'] for x in results),flush=True)
    with (out/'ledger.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,list(results[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(results)
    info=dict(writes=len(ordered),groups=len(queue),input_sha=digest,
              trajectory=hashlib.sha256(track.read_bytes()).hexdigest(),
              prior=hashlib.sha256(prior.read_bytes()).hexdigest(),
              **{k:sum(r[k] for r in results) for k in list(results[0])[1:]})
    if fold is not None:
        info['fold']=fold
    (out/'sealed.json').write_text(json.dumps(info,indent=2))
    print(info)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('sensors','frames','prior','track','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=5)
    run(**vars(p.parse_args()))
