"""Post-revision Transformer edits with exact contribution removal and a later check."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import csv
import json
import numpy as np
import torch

from experiments.s7_cross import low
from experiments.v3f_live import view
from experiments.v3h_rebuild import Frozen
from experiments.v3i_map import ledger_input,load_block,unpack,package,compact
from splatgain.v3i_fusion import world
from splatgain.v3i_learn import load
from splatgain.v3_learn import proposal
from splatgain.v3_learn_data import move,packed,visibility,write_ready
from splatgain.v3b_learn import DelayBuffer
from splatgain.anisotropic import Gaussians
from splatgain.seedmap import SeedMap


def pack_model(p,count):
    n=len(p)
    m=SeedMap(max_additions=3072)
    m.counts=count.astype('i8')
    m.field=Gaussians(torch.arange(n),p[:,:3],p[:,3:12].reshape(-1,3,3),p[:,12:15],
                      p[:,15],p[:,16:])
    return m


def select_sites(revision,conflicts,uv,n=204):
    # Prioritize contested, revisable rays while reserving half for spatial coverage.
    d=np.linalg.norm(revision[:,:3],axis=1)
    color=np.abs(revision[:,6:9]).mean(1)
    rank=revision[:,9]*(np.minimum(d/.02,1.)+color*2.+.15*conflicts)
    order=np.argsort(-rank,kind='stable')
    priority=order[:n//2]
    other=np.sort(order[n//2:])
    if len(other)<n-len(priority):
        raise ValueError('not enough distinct sites')
    chosen=np.r_[priority,other[((np.arange(n-len(priority))+.5)*len(other)/(n-len(priority))).astype(int)]]
    u,v=uv[chosen].T
    return chosen[np.lexsort((v,u//32,v//32))]


def prepare(i,ledger,clip,poses):
    table,T,K,old,stale,conflicts=load_block(ledger/f'{i}.npz')
    if not np.array_equal(T,poses[i]):
        raise ValueError('unexpected camera')
    arr,count=unpack(table,T,K,old,stale,'fused')
    valid=count>1
    undo,nback,_=table.rollback(i,np.arange(len(count)))
    undo[:,:3]=world(undo[:,:3],T)
    undo[~valid,:3]=arr[~valid,:3]
    undo[~valid,3:]=arr[~valid,16:]
    shift=arr[:,:3]-world(old[:,:3],T)
    fraction=1./table.weight.sum(0)
    rev=np.column_stack([shift,undo[:,:3]-arr[:,:3],undo[:,3:]-arr[:,16:],
                         valid,np.linalg.norm(shift,axis=1)>1.e-5,fraction*valid]).astype('f')
    px=table.pixels[0]
    ids=select_sites(rev,conflicts,np.c_[px%640,px//640])
    if not np.all(nback[valid]==count[valid]-1):
        raise ValueError('inexact support withdrawal')
    p=torch.from_numpy(arr)
    def get(k):
        return low(view(clip.sensor(k),poses[k]),poses[k])
    x=dict(p=p[ids],ids=torch.from_numpy(ids),
           meta=torch.tensor(np.stack([~valid,np.log1p(count.astype(float)),fraction],1)[ids],dtype=torch.float32),
           cur=visibility(p,ids,get(i)),old=visibility(p,ids,get(i-3)))
    # The next check is a separate mapping observation absent from the ledger.
    if i+5 in table.ids:
        raise ValueError('witness already contributed')
    following=get(i+5) if i+5 in clip.hashes else None
    return p,count,x,torch.from_numpy(rev[ids]),undo[ids],following,T


def edit(net,route,tokens,policy,sample,packet,rev):
    p,count,x,_,undo,witness,T=sample
    result=net(packet,tokens,route,revision=rev,policy=policy)
    ids=x['ids'].numpy()
    values=proposal(packet,result).cpu()
    revoked=result.revoke.cpu()
    if revoked.any():
        if not torch.all(result.logits[revoked.cuda()].argmax(1)==1):
            raise ValueError('withdrawal is not an edit')
        values[revoked,:3]=torch.tensor(undo[revoked.numpy(),:3])
        values[revoked,16:]=torch.tensor(undo[revoked.numpy(),3:])
        values[revoked,3:16]=x['p'][revoked,3:16]
    m=pack_model(p,count)
    if (m.counts[ids[revoked.numpy()]]<2).any():
        raise ValueError('attempted to remove the last source')
    m.counts[ids[revoked.numpy()]]-=1
    updated,gather,stats=write_ready(m,x,values,result.logits.cpu(),max_splits=16)
    g=gather.numpy()
    unique=np.flatnonzero(np.bincount(g,minlength=len(p)))
    if not np.array_equal(g[:len(unique)],unique):
        raise ValueError('noncanonical rows')
    lineage=np.r_[unique,np.arange(len(p),len(p)+stats['split'])]
    buffer=DelayBuffer(max_splits=16)
    buffer.record(np.arange(len(p)),lineage,packet,result,gather,0)
    stats.update(revoked=int(revoked.sum()),deferred=int(result.defer.sum()),accepted=0,withdrawn=0,
                 unseen=0,stale=0,expired=0)
    if buffer.items is not None and witness is not None:
        updated,extra,detail=buffer.review(updated,lineage,witness,0)
        for k in ('accepted','withdrawn','unseen','stale'):
            stats[k]=detail[k]
        lineage=lineage[extra.numpy()]
    stats['expired']=buffer.expire()
    final=packed(updated.field)
    if revoked.any():
        idx=ids[revoked.numpy()]
        # Children may be appended after the protected, ascending original part.
        lookup={int(k):j for j,k in enumerate(lineage) if k<len(p)}
        dst=np.asarray([lookup[k] for k in idx])
        if not torch.equal(final[dst],values[revoked]) or not np.array_equal(updated.counts[dst],count[idx]-1):
            raise ValueError('reversible state changed in review')
    return compact(final.numpy(),updated.counts),stats,ids[revoked.numpy()]


@torch.no_grad()
def run(ledger,sensors,frames,track,weights,out,arms,workers,*,partition=None):
    import cv2
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    names=[v for v in arms if not (out/v/'done.json').exists()]
    if not names:
        return
    nets={}
    hashes={}
    for name in names:
        model='joint' if name in ('evidence','no_undo') else name
        path=weights/f'{model}_11.pt'
        if model not in nets:
            nets[model]=load(path)
        if nets[model][0].seed!=11 or nets[model][0].label!=model:
            raise ValueError('wrong model')
        hashes[name]=sha256(path.read_bytes()).hexdigest()
    clip=Frozen(sensors,frames) if partition is None else partition
    ids,offsets,receipt=ledger_input(ledger)
    if sha256(track.read_bytes()).hexdigest()!=receipt['trajectory'] or clip.digest!=receipt['input_sha']:
        raise ValueError('wrong inputs')
    with np.load(track) as z:
        poses=dict(zip(z['ids'],z['poses']))
    storage={k:np.empty((offsets[-1]+len(ids)*32,15),'f') for k in names}
    cursors={k:[0] for k in names}
    counts={k:[] for k in names}
    revoked={k:[] for k in names}
    cameras=[]
    with ThreadPoolExecutor(workers) as pool:
        for j in range(0,len(ids),2*workers):
            parts=pool.map(lambda i:prepare(i,ledger,clip,poses),ids[j:j+2*workers])
            for t,sample in enumerate(parts,j):
                x,rev=move(sample[2],'cuda'),sample[3].cuda()
                cameras.append(sample[-1])
                for name in names:
                    model='joint' if name in ('evidence','no_undo') else name
                    policy=name if name in ('evidence','no_undo') else 'full'
                    vals,stat,undo=edit(*nets[model],policy,sample,x,rev)
                    a=cursors[name][-1]
                    storage[name][a:a+len(vals)]=vals
                    cursors[name].append(a+len(vals))
                    counts[name].append(dict(anchor=ids[t],**stat))
                    revoked[name].append(offsets[t]+undo)
            if j%60==0:
                print('updated',j,[sum(r['revoked'] for r in counts[k]) for k in names],flush=True)
    for key in names:
        folder=out/key
        folder.mkdir(exist_ok=True,parents=True)
        rows=counts[key]
        with (folder/'updates.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        np.save(folder/'removed_anchor_rows.npy',np.concatenate(revoked[key]))
        summary={k:sum(r[k] for r in rows) for k in list(rows[0])[1:]}
        info=dict(**summary,model_sha=hashes[key],calls=len(ids),writes=receipt['writes'],sites=204*len(ids))
        package(folder,storage[key][:cursors[key][-1]],cursors[key],cameras,info,key)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('ledger','sensors','frames','track','weights','out'):
        p.add_argument(name,type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--workers',type=int,default=3)
    run(**vars(p.parse_args()))
