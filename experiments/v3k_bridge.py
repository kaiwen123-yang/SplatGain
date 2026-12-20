"""Test short measured subtracks on both sides of a traversal boundary; no pose prior."""
from pathlib import Path
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3j_protocol import LAPS,read
from splatgain.odometry import register,Observation
from splatgain.v3_track import change


def bridge(root,manifest,frames):
    from lz4.frame import decompress
    cv2.setNumThreads(1)
    K=np.load(manifest.parent/'K.npy')
    table={int(r['id']):r for r in read(manifest)}
    ends=[];begins=[]
    for lo,hi in LAPS.values():
        begins.append([i for i in range(lo,lo+16) if i%8!=4])
        ends.append([i for i in range(hi-16,hi) if i%8!=4])
    views={}
    for k in sum(ends+begins,[]):
        raw=decompress(((frames if int(table[k]['map']) else root/'sensor/dense')/str(k)).read_bytes())
        if sha256(raw).hexdigest()!=table[k]['sha']:raise ValueError('changed sensor')
        gray=cv2.cvtColor(np.frombuffer(raw,'u1',count=921600).reshape(480,640,3),cv2.COLOR_RGB2GRAY)
        z=np.frombuffer(raw,'<u2',offset=921600).reshape(480,640).astype('f')*.001
        views[k]=Observation(int(table[k]['t'])*1.e-9,K,gray,z)
    def probe(job):
        a,b=job
        i,j=sorted(job)
        cv2.setRNGSeed(i*11000+j)
        A,u=register(views[i],views[j],more_features=True)
        B,v=register(views[i],views[j],more_features=True,reverse=True)
        if A is None or B is None:return None
        gap,ang=change(A,B)
        if gap>.065 or ang>.035 or min(u['inliers'],v['inliers'])<22:return None
        X=A.copy()
        X[:3,3]=(A[:3,3]+B[:3,3])*.5
        X[:3,:3]=A[:3,:3]@Rotation.from_rotvec(Rotation.from_matrix(A[:3,:3].T@B[:3,:3]).as_rotvec()*.5).as_matrix()
        if np.linalg.norm(X[:3,3])>1.2:return None
        return a,b,np.linalg.inv(X) if a==i else X,min(u['inliers'],v['inliers'])
    with ThreadPoolExecutor(6) as pool:
        for a,b in [(1,2),(2,3),(1,3),(3,1),(2,1),(3,2),(1,1),(2,2),(3,3)]:
            jobs=[(i,j) for i in ends[a-1] for j in begins[b-1]]
            hits=[r for r in pool.map(probe,jobs) if r is not None]
            print(a,b,len(jobs),len(hits),flush=True)
            np.savez(root/f'odom/bridge{a}{b}.npz',ij=np.array([x[:2] for x in hits],int).reshape(-1,2),
                T=np.array([x[2] for x in hits]).reshape(-1,4,4),votes=[x[3] for x in hits])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','manifest','frames'):p.add_argument(k,type=Path)
    bridge(**vars(p.parse_args()))
