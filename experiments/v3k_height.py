"""Signed height offset diagnostic. The relative observation is the nearest source anchor in pose space."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from experiments.v3j_protocol import queries
from experiments.v3e_paired import save
from splatgain.v3i_fusion import pose_cost


def audit(folder,mode,n):
    with np.load(folder/str(n)/'track.npz') as z:
        C=z['poses'][1::3]
    X=np.load(folder/str(n)/'queries.npy')
    offsets=[]
    for i in queries(n):
        T=X[i]
        if not np.isfinite(T).all():continue
        j=np.argmin(pose_cost(C,T))
        offsets.append(C[j,:3,3]-T[:3,3])
    d=np.asarray(offsets)
    return dict(mode=mode,fold=n,valid=len(d),median_y_m=np.median(d[:,1]),
        abs_y_m=np.median(abs(d[:,1])),median_center_m=np.median(np.linalg.norm(d,axis=1)))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('uncentered','corrected','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    save(a.out,[audit(folder,key,i) for folder,key in [(a.uncentered,'initial'),(a.corrected,'corrected')] for i in [1,2,3]])
