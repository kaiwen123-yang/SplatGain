"""Select visible contested physical patches, then test exposure on an unused third sensor."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from functools import lru_cache
import os,sys
import numpy as np
import torch
from lz4.frame import decompress
from experiments.v3m_surface import pick,projected,cell
from experiments.v3j_fit import Packets
from experiments.v3j_protocol import lap
from experiments.v3h_stream_report import publish
from splatgain.v3i_fusion import pose_cost


from scipy.spatial.transform import Rotation
from experiments.v3j_protocol import verify
from splatgain.v3n_surface import match


def run(n):
    torch.set_num_threads(1)
    cor=Path(os.environ['COR'])
    work=cor/'maps'/str(n)
    root=cor/'paths'/str(n)
    data=Packets(root,work)
    K=np.load(root/'K.npy')
    old=None if n=='all' else np.load(Path(os.environ['PREV'])/f'corridor/maps/{n}/selection.npz')['sites']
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
        if old is None:continue
        past.update(groups[old[j]].tolist())
        _,error,pixels,visible=projected(points,data.poses[c],K,view(c))
        def count(q,mask):return len(np.unique(pixels[q][mask[q]]))
        rows.append(dict(fold=n,block=j,total=count(np.arange(len(points)),error),
            old_error=count(old[j],error),new_error=count(selected,error),
            old_visible=count(old[j],visible),new_visible=count(selected,visible),
            old_cells=len(np.unique(groups[old[j]])),new_cells=len(np.unique(groups[selected])),
            retained=int(np.isin(selected,old[j]).sum())))
        if j%150==0:print(n,j,flush=True)
    if old is None:
        np.savez(work/'selection.npz',sites=keys,review=audit,diagnostic=check)
        return
    np.savez(work/'selection.npz',sites=keys,old=old,review=audit,diagnostic=check)
    out=Path('results/v3r')
    summary=dict(fold=n,blocks=len(keys),old_unique=len(past),new_unique=len(chosen_counts),
                 **{k:sum(r[k] for r in rows) for k in list(rows[0])[2:]})
    publish(out,f'surface_{n}',[summary])
    publish(work,'coverage',rows)
    print(summary,flush=True)


def pair(n):
    cor=Path(os.environ['COR'])
    root=cor/f'paths/{n}'
    meta,rows=verify(root)
    work=cor/f'maps/{n}'
    history=work
    with np.load(history/'selection.npz') as z:priority=z['sites']
    poses=set(int(v['id']) for v in rows)
    ids=[]
    sources=[]
    geometry=[]
    other=[]
    for j,on in enumerate(priority):
        with np.load(work/f'pack/{j}.npz') as d:
            p,slots,origin,grid,w,tag=[d[k] for k in ('points','source','ids','grid','weight','tag')]
        if not set(origin)<=poses:raise ValueError('held-out lap')
        used=slots>=0
        if not (w[slots[used],np.where(used)[0]]>0).all():raise ValueError('not a donor')
        src=np.c_[np.full(len(p),origin[0]),np.where(used,origin[slots.clip(min=0)],-1)]
        normal=Rotation.from_quat(p[:,[4,5,6,3]]).as_matrix()[:,:,2]
        uv=np.c_[grid%160,grid//160]
        rank=.25+.08*(tag==3).sum(0)+.15*used
        rank[on]+=2.5
        try:idx,donors,geo=match(p[:,:3],normal,uv,src,rank)
        except ValueError as err:raise ValueError((n,j,len(p),int(used.sum()),str(err))) from err
        valid=donors[:,0]>=0
        assert np.all((src[idx[valid.repeat(2)]]==donors[valid].reshape(-1,1)).any(1))
        assert np.all(donors[valid,0]!=donors[valid,1])
        ids.append(idx)
        sources.append(donors)
        geometry.append(geo)
        other.append(int(np.isin(idx[valid.repeat(2)],on).sum()))
        if not j%120:print(n,j,flush=True)
    g=np.concatenate(geometry)
    u=np.concatenate(sources)
    counts=(np.asarray(sources)[:,:,0]>=0).sum(1)
    g=g[u[:,0]>=0]
    if len(ids)!=meta['anchors']:raise ValueError('wrong number of blocks')
    np.savez(work/'pairs.npz',ids=ids,sources=sources,geometry=geometry)
    info=dict(fold=n,blocks=len(ids),pairs=len(g),multi=int((u[:,0]!=u[:,1]).sum()),
              retained=sum(other),min_pairs=int(counts.min()),limited=int((counts<102).sum()),short=int((counts<32).sum()),median_cm=np.median(g[:,0])*100,p90_cm=np.percentile(g[:,0],90)*100,
              median_offplane_mm=np.median(g[:,1])*1000,median_normal_cos=np.median(g[:,2]))
    publish(Path('results/v3r'),f'sites_{n}',[info])
    print(info,flush=True)


if __name__=='__main__':
    n=int(sys.argv[1])
    run(n)
    pair(n)
