"""Apply frozen, separate site/action predictions and direct controls to the same 3D candidates."""
from pathlib import Path
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import os
from experiments.v3j_fit import Packets
from experiments.v3k_map import make,write
from experiments.v3i_map import package
from experiments.v3l_stream import inference
from splatgain.v3l_learn import packet as prepare
from splatgain.v3k_learn import combine


@torch.no_grad()
def build(root,work,out,variants):
    torch.set_num_threads(1)
    data=Packets(root,work)
    learned={k:inference(k,11,'cuda') for k in variants if k!='direct'}
    arms=[k for k in variants if not (out/k/'done.json').exists()]
    if not arms:return
    arrays={k:np.empty((int(data.offsets[-1]),15),'f') for k in arms}
    all_ids=[]
    action={k:[] for k in arms}
    revoked={k:[] for k in arms}
    with ThreadPoolExecutor(3) as pool:
        for j in range(0,len(data.ids),12):
            for index,block in enumerate(pool.map(lambda i:make(data,i),range(j,min(j+12,len(data.ids)))),j):
                points,chosen,slots,alt,x,rev=block
                f,props=prepare(x,rev)
                feed={k:v.cuda() for k,v in f.items()}
                pred={k:tuple(v.cpu() for v in model(feed)) for k,(model,_) in learned.items()}
                all_ids.append(chosen)
                for name in arms:
                    key=name if name!='direct' else 'split'
                    mode='direct' if name=='direct' else 'both'
                    plan=combine(f,props,pred[key],mode)
                    values=write(points,chosen,slots,alt,plan)
                    a,b=data.offsets[index:index+2]
                    arrays[name][a:b]=values
                    action[name].append(plan['act'].numpy().astype('i1'))
                    revoked[name].append(np.where(plan['revoke'].numpy(),slots,-1).astype('i1'))
            if j%120==0:print(data.meta['fold'],j,flush=True)
    site_digest=sha256(np.stack(all_ids).astype('<i8').tobytes()).hexdigest()
    for key in arms:
        dest=out/key
        dest.mkdir(exist_ok=True,parents=True)
        label=np.stack(action[key])
        if not ((label>0).sum(1)==64).all():raise ValueError('variable budget')
        np.savez(dest/'edit.npz',actions=label,candidates=all_ids,withdrawals=revoked[key])
        info=dict(fold=data.meta['fold'],inputs=data.meta['inputs'],poses=data.meta['poses'],sites=site_digest,
                  model='' if key=='direct' else learned[key][1],
                  edited=int((label>0).sum()),restore=int((label==1).sum()),narrow=int((label==2).sum()),
                  broaden=int((label==3).sum()),refit=int((label==4).sum()))
        package(dest,arrays[key],data.offsets,data.cams,info,key)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('fold',choices=['1','2','3'])
    n=p.parse_args().fold
    z=Path(os.environ['COR'])
    work=z/'maps'/n
    build(z/'sg-v3k/center/splits'/n,work,work/'maps',['direct','split','trace','pool','noedge','group'])
