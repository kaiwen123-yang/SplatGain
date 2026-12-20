"""Materialize retained-lap surfaces. Only mapping sensors are admitted."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import csv,json
import numpy as np
from experiments.v3j_protocol import verify,lap,keep
from experiments.v3i_map import load_block,ledger_input,unpack,compact,package
from splatgain.v3i_fusion import world,pose_cost
from splatgain.v3j_surface import associate,features


def run(root,work):
    import lz4.frame
    import torch
    torch.set_num_threads(1)
    meta,rows=verify(root)
    hashdata={int(v['id']):v['sha'] for v in rows}
    ids,offsets,rec=ledger_input(work/'ledger')
    if ids!=keep(meta['fold'])[1::3] or rec['trajectory']!=meta['poses'] or rec['input_sha']!=meta['inputs']:
        raise ValueError('incorrect fold')
    with np.load(root/'track.npz') as a:
        poses=dict(zip(a['ids'],a['poses'],strict=True))
    @lru_cache(maxsize=60)
    def depth(i):
        buf=lz4.frame.decompress((root/'frames'/str(i)).read_bytes())
        if sha256(buf).hexdigest()!=hashdata[i]:
            raise ValueError('sensor changed')
        return np.frombuffer(buf,'<u2',offset=640*480*3).reshape(480,640)
    cams=np.stack([poses[i] for i in ids])
    packet=work/'pack'
    packet.mkdir(exist_ok=True)
    output=work/'maps/physical'
    vals=np.empty((offsets[-1],15),'f')
    groups=np.array([lap(i) for i in ids])
    def block(j):
        i=ids[j]
        table,T,K,old,stale,conflict=load_block(work/'ledger'/f'{i}.npz')
        if not set(table.ids)<=set(poses) or not np.array_equal(T,poses[i]):
            raise ValueError('unexpected input')
        c=associate(table,T,K,depth,poses)
        feat=features(c,T,old,stale,conflict)
        # Same static footprint and point count for every new update.
        base,count=unpack(c.surface,T,K,old,stale,'fused')
        points=compact(base,count)
        other=groups!=groups[j]
        other&=~np.isin(ids,table.ids)
        idx=np.argsort(np.where(other,pose_cost(cams,T),np.inf),kind='stable')[:2]
        witness=np.asarray(ids)[idx]
        if not other[idx].all() or set(witness)&set(table.ids):
            raise ValueError('non-independent source witness')
        alt=np.column_stack([world(c.alternative[:,:3],T),c.alternative[:,3:]]).astype('f')
        pix=table.pixels[0]
        grid=(pix//640//4)*160+(pix%640)//4
        if not np.isfinite(feat).all() or feat.shape[1]!=38 or not np.array_equal(count,c.count):
            raise ValueError('bad feature packet')
        with (packet/f'{j}.tmp').open('wb') as f:
            np.savez(f,feat=feat.astype('f2'),grid=grid.astype('i2'),witness=witness,
                     source=c.source,ids=table.ids,alternative=alt,points=points,
                     tag=c.label,weight=c.surface.weight)
        (packet/f'{j}.tmp').replace(packet/f'{j}.npz')
        tags=c.label[1:]
        alt_delta=np.linalg.norm(c.original[:,:3]-c.alternative[:,:3],axis=1)
        stats=dict(groups=1,points=len(points),multi=int((count>1).sum()),
                   cross=int((c.surface.weight[abs(table.ids-i)>1280]>0).any(0).sum()),
                   before=int((table.weight[1:]>0).sum()),same=int((tags==1).sum()),
                   unknown=int((tags==0).sum()),occluded=int((tags==2).sum()),
                   free_space=int((tags==3).sum()),ambiguous=int((tags==4).sum()),
                   reversible=int((c.source>=0).sum()),over_mm=int((alt_delta>.001).sum()))
        return points,stats
    stats=[]
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(ids),9):
            for j,(points,r) in enumerate(pool.map(block,range(start,min(start+9,len(ids)))),start):
                vals[offsets[j]:offsets[j+1]]=points
                stats.append(r)
            if not start%90:
                print('associated',start,flush=True)
    sums={k:sum(r[k] for r in stats) for k in stats[0]}
    if sums['multi']!=sums['reversible'] or sums['before']<sums['same']:
        raise ValueError('inconsistent source labels')
    package(output,vals,offsets,cams,dict(fold=meta['fold'],writes=meta['writes']),'physical')
    receipt=dict(fold=meta['fold'],inputs=meta['inputs'],track=meta['poses'],**sums)
    print(receipt,flush=True)
    (packet/'sealed.json').write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','work'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
