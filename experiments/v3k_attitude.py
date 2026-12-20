"""Only measured gravity and wall directions supply global orientation observations."""
from argparse import ArgumentParser
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation
from splatgain.v3k_attitude import optical,timed_gravity,walls,yaw_correction,transport
from experiments.v3e_paired import save


def run(folder,frames,Kfile):
    from lz4.frame import decompress
    C=optical(json.loads((folder/'sensor/tf.json').read_text()))
    imu=np.load(folder/'sensor/imu.npz')
    K=np.load(Kfile)
    rows=[]
    for n in (1,2,3):
        raw=np.load(folder/f'odom/raw{n}.npz')
        ids=raw['ids']
        P=raw['poses']
        level,fused,stats=timed_gravity(imu,raw,C)
        index=np.flatnonzero(ids%8==0)
        def compute(i):
            data=decompress((frames/str(ids[i])).read_bytes())
            z=np.frombuffer(data,'<u2',offset=921600).reshape(480,640)*.001
            return walls(z,K,fused[i])
        with ThreadPoolExecutor(4) as pool:
            summaries=np.stack(list(pool.map(compute,index)))
        yaw,visible=yaw_correction(index,summaries,len(P))
        R=Rotation.from_rotvec(yaw[:,None]*np.array([0.,1.,0.])).as_matrix()@fused
        states=dict(dense=P,level=transport(P,level),inertial=transport(P,fused),axes=transport(P,R))
        for mode,X in states.items():
            length=np.linalg.norm(np.diff(X[:,:3,3],axis=0),axis=1).sum()
            gap=X[-1,:3,3]-X[0,:3,3]
            rows.append(dict(lap=n,arm=mode,path_m=length,endpoint_m=np.linalg.norm(gap),vertical_m=abs(gap[1]),
                    wall_support=visible,anchors=len(index),yaw_span_deg=np.degrees(np.ptp(yaw)),**stats))
            print(n,mode,gap.round(3),np.linalg.norm(gap).round(3),stats,flush=True)
        np.savez(folder/f'odom/axis{n}.npz',ids=ids,measured=raw['measured'],yaw=yaw,**states)
    save(folder/'attitude.csv',rows)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('folder','frames','Kfile'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
