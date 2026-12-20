"""Per-lap dense RGB-D odometry; no query, supplied pose or start/end constraint."""
from argparse import ArgumentParser
from pathlib import Path
import json
from collections import Counter
from hashlib import sha256
import cv2
import numpy as np
from splatgain.odometry import Observation,motion
from splatgain.v3f_retry import RetryTracker
from experiments.v3j_protocol import LAPS,lap,read


def track_one(n,manifest,frames,dense,out):
    from lz4.frame import decompress
    cv2.setNumThreads(1)
    cv2.setRNGSeed(11)
    out.mkdir(exist_ok=True,parents=True)
    manifest=Path(manifest)
    K=np.load(manifest.parent/'K.npy')
    tracker=RetryTracker()
    records=[]
    rows=[r for r in read(manifest) if lap(int(r['id']))==n]
    lo,hi=LAPS[n]
    if [int(r['id']) for r in rows]!=[i for i in range(lo,hi) if i%8!=4]:
        raise ValueError('camera split changed')
    status=Counter()
    for j,r in enumerate(rows):
        i=int(r['id'])
        raw=decompress(((frames if int(r['map']) else dense)/str(i)).read_bytes())
        if sha256(raw).hexdigest()!=r['sha']:
            raise ValueError('wrong image')
        gray=cv2.cvtColor(np.frombuffer(raw,'u1',count=921600).reshape(480,640,3),cv2.COLOR_RGB2GRAY)
        z=np.frombuffer(raw,'<u2',offset=921600).reshape(480,640).astype('f')*.001
        obs=Observation(int(r['t'])*1.e-9,K,gray,z)
        T,meta=tracker.push(obs)
        measured=T is not None
        if not measured:
            dt=obs.time-tracker.reference.time
            inc=np.zeros(6) if tracker.velocity is None else tracker.velocity*dt
            for v,limit in ((inc[:3],.15),(inc[3:],.15)):
                v*=min(1.,limit/max(1.e-8,np.linalg.norm(v)))
            tracker.pose=tracker.pose@motion(inc[:3],inc[3:])
            tracker.reference=obs
            T=tracker.pose.copy()
        status[meta['status'] if measured else 'coast']+=1
        records.append((i,int(r['t']),T,measured))
        if not j%400:print(n,j,dict(status),flush=True)
    k,t,T,m=map(np.array,zip(*records,strict=True))
    np.savez(out/f'raw{n}.npz',ids=k,ns=t,poses=T,measured=m)
    print(n,len(k),status,float(np.linalg.norm(T[-1,:3,3])),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('n',type=int,choices=LAPS)
    for arg in ('manifest','frames','dense','out'):p.add_argument(arg,type=Path)
    track_one(**vars(p.parse_args()))
