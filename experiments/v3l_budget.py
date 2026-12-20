"""Write a bounded field in identical slots, admitting candidates before allocating actions."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import torch
import cv2
from math import log
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from experiments.v3k_map import make,write
from experiments.v3l_stream import inference
from experiments.v3k_budget import admit,LIMIT
from experiments.v3j_fit import Packets
from experiments.v3i_compact import choose
from experiments.v3i_radiance import background
from experiments.v3i_map import package
from splatgain.v3l_learn import packet as prepare
from splatgain.v3k_learn import combine


@torch.no_grad()
def run(root,work,out):
    from lz4.frame import decompress
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    records=Packets(root,work)
    keys=('trace','split','direct','pool','none')
    nets={key:inference(key,11,'cuda')[0] for key in ('trace','split','pool')}
    maps={key:np.empty((LIMIT,15),'f') for key in keys}
    extra=np.empty((LIMIT,14),'f')
    K=np.load(root/'K.npy')
    offsets=[0]
    bg=[0]
    verified=sha256()
    def unpack(j):
        sample=make(records,j)
        with np.load(records.folder/f'{j}.npz') as f:
            ids=admit(f['grid'],sample[1])
        k=records.ids[j]
        packet=decompress((root/'frames'/str(k)).read_bytes())
        if sha256(packet).hexdigest()!=records.hashes[k]:raise ValueError('source changed')
        colour=background(np.frombuffer(packet,'u1',count=921600).reshape(480,640,3),
            np.frombuffer(packet,'<u2',offset=921600).reshape(480,640),K,records.cams[j])
        return sample,ids,colour[choose(colour[:,:3],records.cams[j],K)]
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(records.ids),12):
            for sample,ids,colour in pool.map(unpack,range(start,min(start+12,len(records.ids)))):
                pts,sites,slots,alt,x,rev=sample
                a,b=offsets[-1],offsets[-1]+len(ids)
                l,r=bg[-1],bg[-1]+len(colour)
                if b+r>LIMIT:raise ValueError('too many Gaussians')
                if not np.isin(sites,ids).all():raise ValueError('discarded action candidate')
                verified.update(ids.astype('<i8').tobytes())
                colour[:,7:9]+=.5*log(8.)
                extra[l:r]=colour
                data,props=prepare(x,rev)
                feed={k:v.cuda() for k,v in data.items()}
                for key in keys:
                    q=pts
                    if key!='none':
                        pred=None if key=='direct' else tuple(z.cpu() for z in nets[key](feed))
                        plan=combine(data,props,pred,'direct' if key=='direct' else 'both')
                        q=write(pts,sites,slots,alt,plan)
                    compact=q[ids]
                    compact[:,7:9]+=.5*log(len(pts)/len(ids))
                    maps[key][a:b]=compact
                offsets.append(b)
                bg.append(r)
            if start%120==0:print(start,offsets[-1],bg[-1],flush=True)
    out=out/'maps'
    out.mkdir(parents=True,exist_ok=True)
    v=extra[:bg[-1]]
    np.savez(out/'background.npz',center=v[:,:3],quat=v[:,3:7],log_scale=v[:,7:10],
             opacity_logit=v[:,10],rgb=v[:,11:14],offsets=bg,anchors=records.cams)
    for name in keys:
        tag='limit_'+name
        meta=records.meta
        stats=dict(poses=meta['poses'],inputs=meta['inputs'],fold=meta['fold'],
                   ids=verified.hexdigest(),extra_points=len(v),limit=LIMIT,
                   edits=0 if name=='none' else 64*len(records.ids))
        package(out/tag,maps[name][:offsets[-1]],offsets,records.cams,stats,tag)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for key in ('root','work','out'):p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
