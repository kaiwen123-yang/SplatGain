"""Select visible contested physical patches, then test exposure on an unused third sensor."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from functools import lru_cache
import os,sys
import numpy as np
import torch
from lz4.frame import decompress
from experiments.v3j_fit import Packets
from experiments.v3j_protocol import lap
from experiments.v3h_stream_report import publish
from splatgain.v3i_fusion import pose_cost


def cell(points):
    # An 8 cm physical cell and an unoriented dominant normal axis.
    w,x,y,z=points[:,3:7].T
    axis=np.abs(np.column_stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])).argmax(1)
    q=np.floor(points[:,:3].astype('d')/.08).astype('i8')+32768
    if np.any((q<0)|(q>=65536)):raise ValueError('map bounds')
    return ((q[:,0]<<34)+(q[:,1]<<18)+(q[:,2]<<2)+axis)


def projected(points,T,K,view):
    rgb,z=view
    P=(points[:,:3]-T[:3,3])@T[:3,:3]
    pix=P@K.T
    u,v=np.rint(pix[:,:2]/P[:,2:3].clip(.1)).astype('i8').T
    inside=(P[:,2]>.3)&(P[:,2]<=8.)&(u>=0)&(v>=0)&(u<640)&(v<480)
    u=u.clip(0,639)
    v=v.clip(0,479)
    d=z[v,u]
    delta=d-P[:,2]
    # A point behind a nearer measured surface is not a free-space violation.
    valid=inside&(d>=.3)&(d<=8.)
    front=valid&(delta>=-.065)
    image=v*640+u
    winner=np.full(640*480,np.inf)
    np.minimum.at(winner,image[inside],P[inside,2])
    exposed=front&(P[:,2]<=winner[image]+.04)
    photo=np.abs(points[:,11:14]-rgb[v,u]/255.).mean(1)
    area=(np.exp(points[:,7]+points[:,8])*K[0,0]*K[1,1]/P[:,2].clip(.1)**2).clip(.15,12.)
    score=exposed*(1.+np.sqrt(area))*(.2+3*np.clip(delta/.1,0,1)+photo.clip(0,.5))
    return score,exposed&(delta>.1),image,exposed


def pick(key,grid,score):
    # Max one representative per oriented voxel, then spread representatives over the image.
    order=np.argsort(-score,kind='stable')
    _,first=np.unique(key[order],return_index=True)
    distinct=order[np.sort(first)]
    tile=(grid[distinct]//160//8)*20+grid[distinct]%160//8
    _,first=np.unique(tile,return_index=True)
    broad=distinct[np.sort(first)][:102]
    left=distinct[~np.isin(distinct,broad)]
    out=np.r_[broad,left][:204]
    if len(out)<204:out=np.r_[out,order[~np.isin(order,out)]][:204]
    if len(np.unique(out))!=204:raise ValueError('not enough candidates')
    pos=grid[out]
    return out[np.lexsort((pos%160,pos//160))]


def run(n):
    torch.set_num_threads(1)
    cor=Path(os.environ['COR'])
    work=cor/'maps'/str(n)
    root=cor/'sg-v3k/center/splits'/str(n)
    data=Packets(root,work)
    K=np.load(root/'K.npy')
    old=np.load(Path(os.environ['LAST'])/f'corridor/maps/{n}/maps/trace/edit.npz')['candidates']
    @lru_cache(40)
    def view(i):
        raw=decompress((root/'frames'/str(i)).read_bytes())
        if sha256(raw).hexdigest()!=data.hashes[i]:raise ValueError('image changed')
        return np.frombuffer(raw,'u1',count=921600).reshape(480,640,3),np.frombuffer(raw,'<u2',offset=921600).reshape(480,640)*.001
    keys=[]
    audit=[]
    check=[]
    chosen_counts=Counter()
    past=set()
    rows=[]
    ids=np.asarray(data.ids)
    for j,i in enumerate(ids):
        with np.load(data.folder/f'{j}.npz') as p:
            points,grid,pairs,tags,sources=[p[t] for t in ('points','grid','witness','tag','ids')]
        forbidden=set(sources)|{i,i-3}
        other=[int(ids[t]) for t in np.argsort(pose_cost(data.cams,data.poses[i]),kind='stable')
               if lap(ids[t])!=lap(i) and ids[t] not in forbidden][:3]
        if len(other)!=3 or list(pairs)!=other[:2]:raise ValueError('witness changed')
        a,b,c=other
        raw,_,_,_=projected(points,data.poses[a],K,view(a))
        groups=cell(points)
        novelty=np.fromiter((1./np.sqrt(1+chosen_counts[int(g)]) if int(g) in chosen_counts else 1. for g in groups),dtype='f')
        conflict=((tags==3).sum(0)+.25*(tags==4).sum(0))
        score=(raw+.12+.18*conflict)*novelty
        selected=pick(groups,grid,score)
        keys.append(selected)
        audit.append(b)
        check.append(c)
        chosen_counts.update(int(g) for g in groups[selected])
        past.update(groups[old[j]].tolist())
        _,error,pixels,visible=projected(points,data.poses[c],K,view(c))
        def count(q,mask):return len(np.unique(pixels[q][mask[q]]))
        rows.append(dict(fold=n,block=j,total=count(np.arange(len(points)),error),
            old_error=count(old[j],error),new_error=count(selected,error),
            old_visible=count(old[j],visible),new_visible=count(selected,visible),
            old_cells=len(np.unique(groups[old[j]])),new_cells=len(np.unique(groups[selected])),
            retained=int(np.isin(selected,old[j]).sum())))
        if j%150==0:print(n,j,flush=True)
    np.savez(work/'selection.npz',sites=keys,old=old,review=audit,diagnostic=check)
    out=Path('results/v3m')
    summary=dict(fold=n,blocks=len(keys),old_unique=len(past),new_unique=len(chosen_counts),
                 **{k:sum(r[k] for r in rows) for k in list(rows[0])[2:]})
    publish(out,f'surface_{n}',[summary])
    publish(work,'coverage',rows)
    print(summary,flush=True)


if __name__=='__main__':run(int(sys.argv[1]))
