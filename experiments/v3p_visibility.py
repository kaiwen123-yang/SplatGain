"""Review the measured field of view of both corridor witnesses, without withheld queries."""
import os
from pathlib import Path
import numpy as np
import torch
from experiments.v3h_stream_report import publish
from experiments.v3p_board import image
from splatgain.v3_learn_data import project
from types import SimpleNamespace


def run():
    torch.set_num_threads(1)
    cor=Path(os.environ['COR'])
    records=[]
    for n in (1,2,3):
        root=cor/f'sg-v3k/center/splits/{n}'
        with np.load(root/'track.npz') as z:
            tracks=dict(zip(z['ids'],z['poses'],strict=True))
        K=np.load(root/'K.npy')
        K[:2,2]-=1
        K[:2]/=4
        folder=cor/f'maps/{n}/pack'
        counts=[[],[]]
        for j in range(len(tracks)//3):
            with np.load(folder/f'{j}.npz') as z:
                ids=z['witness']
                xyz=z['points'][:,:3].copy()
            for pos,k in enumerate(ids):
                fr=SimpleNamespace(K=K,pose=tracks[k],size=(120,160))
                uv,dep=project(torch.as_tensor(xyz),fr)
                seen=(dep>.05)&(uv[:,0]>-8)&(uv[:,0]<168)&(uv[:,1]>-8)&(uv[:,1]<128)
                hits=int(seen.sum())
                if hits<16:
                    p=torch.zeros(len(xyz),19)
                    p[:,:3]=torch.as_tensor(xyz)
                    p[:,3:12]=torch.eye(3).flatten()
                    p[:,12:15]=-5.
                    v=dict(T=torch.tensor(fr.pose).float(),lens=torch.tensor([K[0,0],K[1,1],K[0,2],K[1,2]]).float(),
                           uv=torch.zeros(8,4,2))
                    im=image(p,fr,uv[:8],v)
                    assert im.shape==(8,4,5) and torch.isfinite(im).all()
                    if hits==0:assert not im.any()
                counts[pos].append(hits)
        for pos,q in enumerate(counts):
            records.append(dict(fold=n,witness=pos+1,blocks=len(q),empty=q.count(0),partial=sum(0<t<16 for t in q),minimum=min(q)))
    print(records,flush=True)
    publish(Path('results/v3p'),'visibility',records)


if __name__=='__main__':run()
