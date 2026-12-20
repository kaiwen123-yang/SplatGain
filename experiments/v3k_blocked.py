"""Hold out temporal groups of inter-lap constraints and check predictions in the map gauge."""
from pathlib import Path
from argparse import ArgumentParser
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3k_graph import Lap,build
from experiments.v3j_protocol import LAPS
from experiments.v3j_independent import links
from experiments.v3e_paired import save


def folds(edges,k=5):
    # Never break a cluster of nearby anchor times solely to balance the number of matches.
    blocks=np.asarray([i//256 for i,_,_,_ in edges])
    labels=np.searchsorted(np.unique(blocks),blocks)%k
    if len(np.unique(labels))!=k:raise ValueError('need five full groups')
    for h in range(k):
        out=np.flatnonzero(labels==h)
        test=np.asarray([edges[i][:2] for i in out])
        # Keep an extra temporal buffer on both sensors, including on a block boundary.
        train=[e for e,group in zip(edges,labels,strict=True)
               if group!=h and (abs(test-np.asarray(e[:2]))>24).all()]
        if len(train)<5:raise ValueError('too few remaining links')
        yield h,train,[edges[i] for i in out]


def run(root,links_root,frames,Kfile,out):
    rows=[]
    K=np.load(Kfile)
    for n in LAPS:
        pair=[i for i in LAPS if i!=n]
        for version,kind,floor,include,legacy in [
                ('gravity','level',False,False,False),('inertial','inertial',False,False,False),
                ('walls','axes',False,False,False),('floor','axes',True,False,False),
                ('uncentred','axes',True,True,True),('full','axes',True,True,False)]:
            a,b=[Lap(root,frames,K,i,kind,floor=floor) for i in pair]
            valid=[v for v in links(links_root,*pair) if v[0] in a.valid and v[1] in b.valid]
            residuals=[]
            train=[]
            for k,seen,test in folds(valid):
                M,stats=build(deepcopy(a),deepcopy(b),root,links_root,include,legacy=legacy,observations=seen)
                for i,j,D,_ in test:
                    e=np.linalg.solve(M[i]@D,M[j])
                    residuals.append([np.linalg.norm(e[:3,3]),np.degrees(Rotation.from_matrix(e[:3,:3]).magnitude())])
                train.append(len(seen))
            assert len(residuals)==len(valid)
            gap,angle=np.asarray(residuals).T
            row=dict(fold=n,mode=version,tests=len(valid),train_min=min(train),train_max=max(train),
                     median_m=np.median(gap),p90_m=np.percentile(gap,90),under20_pct=(gap<.2).mean()*100,
                     median_deg=np.median(angle),p90_deg=np.percentile(angle,90))
            rows.append(row)
            print(n,version,row['tests'],row['median_m'],row['p90_m'],flush=True)
    save(out,rows)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','links_root','frames','Kfile','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
