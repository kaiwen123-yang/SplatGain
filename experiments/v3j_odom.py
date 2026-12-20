"""From-scratch lap odometry. Reads no old camera pose, global graph, or scoring image."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import cv2
import numpy as np
import json
from experiments.v3j_protocol import LAPS,lap
from experiments.v3h_common import read
from splatgain.odometry import Observation,motion
from splatgain.v3f_retry import RetryTracker


def run(n,sensors,cache,out):
    import lz4.frame
    cv2.setNumThreads(1)
    cv2.setRNGSeed(11)
    rows=[r for r in read(sensors/'list.csv') if lap(int(r['id']))==n and r['map']=='1']
    lo,hi=LAPS[n]
    if [int(r['id']) for r in rows]!=[i for i in range(lo,hi) if i%8 in (0,3,6)]:
        raise ValueError('wrong inputs for local tracking')
    K=np.load(sensors/'K.npy')
    track=RetryTracker()
    trajectory=[]
    stats=Counter()
    for j,r in enumerate(rows):
        i=int(r['id'])
        pkt=lz4.frame.decompress((cache/str(i)).read_bytes())
        if sha256(pkt).hexdigest()!=r['sha']:
            raise ValueError('bad input')
        gray=cv2.cvtColor(np.frombuffer(pkt,'u1',count=921600).reshape(480,640,3),cv2.COLOR_RGB2GRAY)
        z=np.frombuffer(pkt,'<u2',offset=921600).reshape(480,640).astype('f')*.001
        obs=Observation(int(r['t'])*1.e-9,K,gray,z)
        T,status=track.push(obs)
        measured=T is not None
        if not measured:
            # Maintain a prior for graph initialization; never count it as a measured pose.
            dt=obs.time-track.reference.time
            step=np.zeros(6) if track.velocity is None else track.velocity*dt
            for v,limit in ((step[:3],.20),(step[3:],.20)):
                v*=min(1.,limit/max(1.e-8,np.linalg.norm(v)))
            track.pose=track.pose@motion(step[:3],step[3:])
            track.reference=obs
            T=track.pose.copy()
        if not np.isfinite(T).all():
            raise ValueError('invalid trajectory')
        stats[status['status'] if measured else 'coast']+=1
        trajectory.append((i,measured,T))
        if not j%200:
            print(n,j,dict(stats),flush=True)
    keys,measured,poses=map(np.asarray,zip(*trajectory))
    out.mkdir(exist_ok=True,parents=True)
    np.savez(out/f'odom{n}.npz',ids=keys,measured=measured,poses=poses)
    result=dict(lap=n,frames=len(keys),measured=int(measured.sum()),coast=int((~measured).sum()),
                path_m=float(np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1).sum()),
                closure_m=float(np.linalg.norm(poses[-1,:3,3]-poses[0,:3,3])))
    (out/f'odom{n}.json').write_text(json.dumps(result))
    print(result,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('n',type=int,choices=LAPS)
    for k in ('sensors','cache','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
