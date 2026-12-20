"""Per-anchor admission before writing a point-budgeted map. Same IDs in both interventions."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import math
import cv2
import numpy as np
import torch
from experiments.v3j_fit import Packets,predict
from experiments.v3i_map import package
from experiments.v3i_compact import interleave,choose
from experiments.v3i_radiance import background
from splatgain.v3j_update import SurfaceUpdate

LIMIT=1250000


def admission(grid):
    """Fix a spatially stratified eighth of the candidates, independent of either decision."""
    n=len(grid)//8
    if n<1 or np.any(grid>=19200) or np.any(grid<0) or len(np.unique(grid))!=len(grid):
        raise ValueError('invalid grid')
    v,u=np.divmod(grid,160)
    order=np.argsort(interleave(u)|(interleave(v)<<1),kind='stable')
    return np.sort(order[((np.arange(n)+.5)*len(grid)/n).astype(int)])


@torch.no_grad()
def run(root,work,out):
    import lz4.frame
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    data=Packets(root,work)
    payload=torch.load(out/'joint/model.pt',weights_only=True,map_location='cuda')
    if (payload['meta']['poses'],payload['meta']['inputs'])!=(data.meta['poses'],data.meta['inputs']):
        raise ValueError('model mismatch')
    net=SurfaceUpdate().cuda().eval()
    net.load_state_dict(payload['state'])
    K=np.load(root/'K.npy')
    counts=[0]
    radiance=[0]
    results={name:np.empty((LIMIT,15),'f') for name in ('small_direct','small_joint')}
    colours=np.empty((LIMIT,14),'f')
    record=sha256()
    for j,block,_ in data.stream(list(range(len(data.ids))),False):
        T=data.cams[j]
        i=data.ids[j]
        keep=admission(block[2])
        record.update(np.asarray([i,len(keep)],'<i8').tobytes()+keep.astype('<i8').tobytes())
        packet=lz4.frame.decompress((root/'frames'/str(i)).read_bytes())
        if sha256(packet).hexdigest()!=data.hashes[i]:
            raise ValueError('colour input mismatch')
        rgb=np.frombuffer(packet,'u1',count=921600).reshape(480,640,3)
        depth=np.frombuffer(packet,'<u2',offset=921600).reshape(480,640)
        proxy=background(rgb,depth,K,T)
        bg=proxy[choose(proxy[:,:3],T,K)]
        l,r=radiance[-1],radiance[-1]+len(bg)
        a,b=counts[-1],counts[-1]+len(keep)
        if b+r>LIMIT:
            raise ValueError('over admission budget')
        bg[:,7:9]+=.5*math.log(8.)
        colours[l:r]=bg
        updated=predict(net,block,T,False)[0].cpu().numpy()
        for name,p in zip(results,[block[0],updated],strict=True):
            q=p[keep]
            q[:,7:9]+=.5*math.log(8.)
            results[name][a:b]=q
        counts.append(b)
        radiance.append(r)
        if j%100==0:
            print('admitted',j,b,r,flush=True)
    v=colours[:radiance[-1]]
    np.savez(out/'budget_background.npz',center=v[:,:3],quat=v[:,3:7],log_scale=v[:,7:10],
             opacity_logit=v[:,10],rgb=v[:,11:14],offsets=radiance,anchors=data.cams)
    for name,pts in results.items():
        stats=dict(fold=data.meta['fold'],poses=data.meta['poses'],inputs=data.meta['inputs'],
                   extra_points=len(v),limit=LIMIT,ids_sha=record.hexdigest())
        package(out/name,pts[:counts[-1]],counts,data.cams,stats,name)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','work','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
