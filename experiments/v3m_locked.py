"""Supplement: lock positions shared by all arms, permit no-op without backfill."""
import os,sys
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from experiments.v3m_board import apply_block,Packets,make,model,package,packet,publish
from splatgain.v3m_gate import lock,GATES


@torch.no_grad()
def run(n):
    torch.set_num_threads(1)
    r=Path(os.environ['COR'])
    root=r/f'sg-v3k/center/splits/{n}'
    work=r/f'maps/{n}'
    data=Packets(root,work)
    with np.load(work/'selection.npz') as z:sites=z['sites']
    models={k:model(k,11) for k in GATES}
    totals={k:np.empty((data.offsets[-1],15),'f') for k in GATES}
    actions={k:[] for k in GATES}
    reviews={k:[] for k in GATES}
    removals={k:[] for k in GATES}
    offers=[]
    def read(j):return make(data,j,sites=sites[j],review=True)
    with ThreadPoolExecutor(2) as pool:
        for start in range(0,len(sites),6):
            for j,block in enumerate(pool.map(read,range(start,min(len(sites),start+6))),start):
                pts,ids,slots,alt,x,rev,v=block
                lo,hi=data.offsets[j:j+2]
                f,props=packet(x,rev)
                feed={k:z.cuda() for k,z in f.items()}
                offer=f['direct'].masked_fill(~f['valid'],-torch.inf).amax(1).argsort(descending=True,stable=True)[:64]
                offers.append(offer.numpy())
                for k,(net,_) in models.items():
                    out=None if net is None else tuple(v.cpu() for v in net(feed))
                    act=lock(f,out)
                    if not torch.isin(torch.where(act>=0)[0],offer).all():raise ValueError('refilled')
                    values,undo=apply_block(block[:-1],props,act,v,True)
                    totals[k][lo:hi]=values
                    actions[k].append((act+1).numpy().astype('i1'))
                    reviews[k].append(undo.numpy())
                    removals[k].append(np.where(((act==0)&~undo).numpy(),slots,-1).astype('i2'))
            if start%120==0:print(n,start,flush=True)
    receipts=[]
    for k in GATES:
        d=work/'maps'/k
        d.mkdir(exist_ok=True,parents=True)
        plan=np.stack(actions[k])
        undo=np.stack(reviews[k])
        np.savez(d/'edit.npz',actions=plan,rolled=undo,withdrawals=removals[k],candidates=sites,offers=offers)
        stat=dict(fold=n,inputs=data.meta['inputs'],poses=data.meta['poses'],
               sites=sha256(sites.astype('<i8').tobytes()).hexdigest(),model=models[k][1],offered=64*len(plan),
               executed=int((plan>0).sum()),skipped=int(64*len(plan)-(plan>0).sum()),
               rolled=int(undo.sum()),removed=int((np.stack(removals[k])>=0).sum()))
        package(d,totals[k],data.offsets,data.cams,stat,k)
        receipts.append(dict(arm=k,**stat))
    publish(work,'locked',receipts)


if __name__=='__main__':run(int(sys.argv[1]))
