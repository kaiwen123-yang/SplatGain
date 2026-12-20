"""One common set of disjoint physical pairs per retained sensor block."""
from pathlib import Path
import os,sys
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3h_stream_report import publish
from experiments.v3j_protocol import verify
from splatgain.v3n_surface import match


def run(n):
    cor=Path(os.environ['COR'])
    root=cor/f'sg-v3k/center/splits/{n}'
    meta,rows=verify(root)
    work=cor/f'maps/{n}'
    history=Path(os.environ['PREV'])/f'corridor/maps/{n}'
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
    publish(Path('results/v3n'),f'sites_{n}',[info])
    print(info,flush=True)


if __name__=='__main__':run(int(sys.argv[1]))
