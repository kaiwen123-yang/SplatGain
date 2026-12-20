"""Materialise full 3DGS maps with a common ray population and different update rules."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from splatgain.v3i_fusion import Ledger,world

BASIC=('single','rigid','stale','fused')


def load_block(path):
    with np.load(path,allow_pickle=False) as data:
        table=Ledger(*(data[k] for k in ('ids','pixels','values','weight')))
        return table,data['T'],data['K'],data['old'],data['stale'],data['conflict']


def shape(table,T,K):
    # Depth discontinuities and unsupported tangents fall back to fronto-parallel.
    from splatgain.seedmap import _axes
    y,x=np.divmod(table.pixels[0],640)
    if (x%4!=1).any() or (y%4!=1).any():
        raise ValueError('unexpected ray layout')
    idx=(y//4)*160+x//4
    xyz=np.zeros((120,160,3),'d')
    xyz.reshape(-1,3)[idx]=table.values[0,:,:3]
    z=xyz[:,:,2]
    axes,_=_axes(xyz,z>0,idx,T[:3,:3])
    sigma=2.85*table.values[0,:,2:3]/np.sqrt(K[0,0]*K[1,1])
    scales=np.log(sigma*np.array([1.,1.,.22]))
    return axes,scales


def unpack(table,T,K,old,stale,mode):
    fused,count,w=table.check()
    candidate=dict(fused=fused,single=table.values[0],rigid=old,stale=stale)[mode]
    axes,scales=shape(table,T,K)
    p=np.column_stack([world(candidate[:,:3],T),axes.reshape(-1,9),scales,
                       np.full(len(candidate),np.log(9.)),candidate[:,3:]]).astype('f')
    if mode=='single':
        count=np.ones_like(count)
    return p,count


def compact(p,counts):
    q=Rotation.from_matrix(p[:,3:12].reshape(-1,3,3)).as_quat()[:,[3,0,1,2]]
    data=np.column_stack((p[:,:3],q,p[:,12:19],counts)).astype('f')
    if not np.isfinite(data).all() or (counts<1).any():
        raise ValueError('invalid Gaussian')
    return data


def package(out,arr,offsets,cameras,stats,mode):
    if len(offsets)!=len(cameras)+1 or offsets[0]!=0 or offsets[-1]!=len(arr):
        raise ValueError('wrong grouping')
    if (np.diff(offsets)<0).any() or not len(arr):
        raise ValueError('bad offsets')
    out.mkdir(parents=True,exist_ok=True)
    tmp=out/'field.tmp.npz'
    np.savez(tmp,center=arr[:,:3],quat=arr[:,3:7],log_scale=arr[:,7:10],
             opacity_logit=arr[:,10],rgb=arr[:,11:14],counts=arr[:,14].astype('i2'),
             offsets=np.asarray(offsets),anchors=np.asarray(cameras))
    tmp.replace(out/'field.npz')
    result=dict(version=mode,points=len(arr),groups=len(cameras),**stats)
    (out/'done.json').write_text(json.dumps(result,indent=2))
    print('sealed',result,flush=True)


def ledger_input(folder):
    receipt=json.loads((folder/'sealed.json').read_text())
    with (folder/'ledger.csv').open() as f:
        rows=list(csv.DictReader(f))
    ids=[int(r['anchor']) for r in rows]
    offsets=np.r_[0,np.cumsum([int(r['points']) for r in rows])]
    expected=list(range(3,10204,8))
    writes=3827
    if 'fold' in receipt:
        from experiments.v3j_protocol import keep
        keys=keep(receipt['fold'])
        expected,writes=keys[1::3],len(keys)
    if ids!=expected or receipt['points']!=offsets[-1] or receipt['writes']!=writes:
        raise ValueError('incorrect source ledger')
    return ids,offsets,receipt


def build(ledger,out,workers,modes=BASIC):
    import torch
    torch.set_num_threads(1)
    ids,offsets,receipt=ledger_input(ledger)
    if not modes or len(set(modes))!=len(modes) or not set(modes).issubset(BASIC):
        raise ValueError('invalid map selection')
    available=[m for m in modes if not (out/m/'done.json').is_file()]
    if not available:
        return
    fields={k:np.empty((offsets[-1],15),'f') for k in available}
    cameras=[]
    def convert(i):
        table,T,K,old,stale,_=load_block(ledger/f'{i}.npz')
        p,count=unpack(table,T,K,old,stale,'fused')
        block=compact(p,count)
        variants={}
        for k in available:
            v=block.copy()
            if k!='fused':
                candidate=dict(rigid=old,stale=stale,single=table.values[0])[k]
                v[:,:3]=world(candidate[:,:3],T)
                v[:,11:14]=candidate[:,3:]
                if k=='single':
                    v[:,14]=1
                else:
                    with np.load(ledger/f'{i}.npz') as a:
                        v[:,14]=(a['old_weights']>0).sum(0)
            if not np.isfinite(v).all():
                raise ValueError('invalid sample')
            variants[k]=v
        return T,variants
    with ThreadPoolExecutor(workers) as pool:
        for j in range(0,len(ids),2*workers):
            for ix,(T,variants) in enumerate(pool.map(convert,ids[j:j+2*workers]),j):
                cameras.append(T)
                for k,v in variants.items():
                    fields[k][offsets[ix]:offsets[ix+1]]=v
            if j%120==0:
                print('assembled',j,flush=True)
    for k,v in fields.items():
        package(out/k,v,offsets,cameras,dict(writes=receipt['writes']),k)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('ledger',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--modes',nargs='+',choices=BASIC,default=BASIC)
    build(**vars(p.parse_args()))
