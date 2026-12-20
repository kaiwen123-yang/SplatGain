"""Build from an empty map, exactly the v3f writes and 32 frozen D5 batches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

from experiments.s7_cross import low
from experiments.v3f_live import Stream, d5, manifest, view
from experiments.v3h_inputs import writes
from splatgain.stream import SensorFrame


def read_poses(file, expected):
    with np.load(file, allow_pickle=False) as z:
        ids, poses = z['ids'], z['poses']
    if (not np.array_equal(ids, expected) or poses.shape!=(len(ids),4,4)
            or not np.isfinite(poses).all() or not np.allclose(poses[:,3],[0,0,0,1])
            or not np.allclose(poses[:,:3,:3].transpose(0,2,1)@poses[:,:3,:3],np.eye(3),atol=1e-6)
            or not np.allclose(np.linalg.det(poses[:,:3,:3]),1.,atol=1e-6)):
        raise ValueError('invalid or changed trajectory support')
    return {int(k):p for k,p in zip(ids,poses)}


class Frozen:
    def __init__(self, sensors, cache):
        self.folder = cache
        self.K = np.load(sensors/'K.npy')
        self.times = manifest(sensors)
        self.digest = hashlib.sha256((sensors/'list.csv').read_bytes()).hexdigest()
        if (cache/'sealed').read_text().strip()!=self.digest:
            raise ValueError('unsealed or changed sensor stream')
        with (sensors/'list.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.order=writes(rows)
        self.hashes={int(r['id']):r['sha'] for r in rows if int(r['map'])}

    def packet(self,i):
        from lz4.frame import decompress
        if i not in self.hashes:
            raise ValueError('not a write')
        b = decompress((self.folder/str(i)).read_bytes())
        if hashlib.sha256(b).hexdigest()!=self.hashes[i]:
            raise ValueError('changed sensor')
        return b

    def depth(self,i,packet=None):
        b = self.packet(i) if packet is None else packet
        return np.frombuffer(b,dtype='<u2',offset=640*480*3).reshape(480,640).astype('f')/1000.

    def sensor(self,i):
        b = self.packet(i)
        x = np.frombuffer(b,dtype='u1',count=640*480*3).reshape(480,640,3).astype('f')/255.
        return SensorFrame(str(i),self.times[i]*1.e-9,self.K.copy(),x,self.depth(i,b))


def run(sensors,cache,lib,trajectory,source,out):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    clip=Frozen(sensors,cache)
    with (source/'issued.csv').open() as f:
        old=list(csv.DictReader(f))
    if [(int(r['id']),int(r['ns'])) for r in old]!=list(clip.times.items()):
        raise ValueError('clock changed')
    trace=read_poses(trajectory,[int(r['id']) for r in old if r['T_wc']])
    if [int(r['id']) for r in old if int(r['write'])]!=clip.order:
        raise ValueError('write ledger changed')
    poses = {i:trace[i] for i in clip.order}
    with np.load(source/'D5.npz',allow_pickle=False) as prior:
        steps=prior['steps']
    out.mkdir(parents=True,exist_ok=False)
    start=monotonic()
    s=Stream(19200+len(poses)*3072,lib)
    counts={}
    with (out/'progress.csv').open('x') as f:
        writer=csv.writer(f)
        writer.writerow(['index','n','points','depth_pixels'])
        for j,(i,T) in enumerate(poses.items()):
            x=clip.sensor(i)
            counts[i]=int(np.count_nonzero(x.depth))
            s.integrate(i,low(view(x,T),T))
            writer.writerow([i,s.frames,s.n,counts[i]])
            if not j%200:
                print('integrate',j,i,s.n,round(monotonic()-start,1),flush=True)
                f.flush()
    if s.frames!=3827 or s.n!=len(s.model().counts):
        raise ValueError('did not complete')
    model=s.model()
    print('D0',s.frames,s.n,flush=True)
    model.save(out/'D0.npz')
    d5(clip,poses,counts,model,out,fixed_steps=steps)
    with np.load(out/'D5.npz') as z:
        if not np.array_equal(z['steps'],steps) or len(z['center'])!=s.n:
            raise ValueError('changed optimization')
    result=dict(n=s.frames,points=s.n,scheduled=len(set(steps.ravel())),
                sensor_sha=clip.digest,trajectory_sha=hashlib.sha256(trajectory.read_bytes()).hexdigest(),
                singleton=int((model.counts==1).sum()),seconds=monotonic()-start)
    (out/'done.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('sensors','cache','lib','trajectory','source','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
