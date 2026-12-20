"""One fixed camera trajectory. Output both the static union and pose-selected layers."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np
from experiments.v3h_render import scene,digest
from experiments.v3e_measure import FRAMES
from splatgain.v3i_fusion import pose_cost


def source_layers(cameras,offsets,T,limit=3):
    """Choose from estimated poses only, without frame IDs, pixels or lap numbers."""
    if (limit<1 or len(offsets)!=len(cameras)+1 or offsets[0]!=0 or (np.diff(offsets)<0).any()
            or not np.isfinite(T).all()):
        raise ValueError('invalid layers')
    error=pose_cost(cameras,T)
    best=np.argsort(error,kind='stable')[:limit]
    weights=np.exp(-.5*(error[best]-error[best[0]])/.28**2)
    return [(int(j),int(offsets[j]),int(offsets[j+1]),float(w)) for j,w in zip(best,weights)]


def combine(global_image,global_alpha,local_image,local_alpha):
    """Keep local hit depth; use the complete map at insufficient opacity."""
    import torch
    c=local_image[...,:3]+(1.-local_alpha)*(global_image[...,:3]-.05)
    z=torch.where(local_alpha>=.5,local_image[...,3:4],global_image[...,3:4])
    return torch.cat((c,z),-1),torch.where(local_alpha>=.5,local_alpha,global_alpha)


def check_index(n,offsets,cameras,groups=1276):
    if (len(offsets)!=groups+1 or offsets[-1]!=n or offsets[0]!=0 or (np.diff(offsets)<=0).any()
            or cameras.shape!=(groups,4,4) or not np.isfinite(cameras).all()):
        raise ValueError('misaligned map index')


def write(folder,i,im,alpha):
    import torch
    import lz4.frame
    rgb=(im[0,:,:,:3]*255).clamp(0,255).byte().cpu().numpy()
    z=torch.where(alpha[0,:,:,0]>=.5,im[0,:,:,3],0.).cpu().numpy()
    if not torch.isfinite(im).all().item() or not torch.isfinite(alpha).all().item() or (z<0).any():
        raise ValueError('invalid rendering')
    tmp=folder/f'{i}.tmp'
    tmp.write_bytes(lz4.frame.compress(rgb.tobytes()+z.astype('<f4').tobytes()))
    tmp.replace(folder/str(i))


def rank_blocks(cameras,T,offsets,sizes=(1,3,9,27,81)):
    """Disjoint near-to-far support blocks. No lap or timestamp feature."""
    cost=pose_cost(cameras,T)
    order=np.argsort(cost,kind='stable')
    lo=0
    for hi in sizes:
        if not lo<hi<=len(order):
            raise ValueError('invalid tier sizes')
        yield [(int(j),int(offsets[j]),int(offsets[j+1])) for j in order[lo:hi]]
        lo=hi


def run(field,views,intrinsics,dest,variant,old_ledger=None,track=None,static=False,local=False,limit=3,
        tiered=False):
    import torch
    import gsplat
    torch.set_num_threads(1)
    X=np.load(views)
    if np.isfinite(X[:,0,0]).sum()!=1270:
        raise ValueError('wrong camera coverage')
    p,q,s,o,c,sh=scene(field)
    if old_ledger:
        with old_ledger.open() as f:
            rows=list(csv.DictReader(f))
        if [int(r['index']) for r in rows]!=[k for k in range(10204) if k%8 in (0,3,6)]:
            raise ValueError('wrong old write log')
        with np.load(track) as t:
            lookup=dict(zip(t['ids'],t['poses']))
        cameras=np.stack([lookup[i] for i in range(3,10204,8)])
        # Group old Gaussians by their actual birth region. D5 has no topology change.
        offsets=np.r_[0,[int(r['points']) for r in rows if int(r['index'])%8==6],len(p)]
    else:
        with np.load(field) as z:
            cameras,offsets=z['anchors'],z['offsets']
    check_index(len(p),offsets,cameras)
    if sh is not None:
        raise ValueError('expected a group-indexed map')
    K=torch.as_tensor(np.load(intrinsics),device='cuda',dtype=torch.float32)[None]
    K[:,:2,2]+=.5
    output=[variant]+([variant+'_union'] if static else [])+([variant+'_only'] if local else [])
    tag=dict(model=digest(field),views=digest(views),K=digest(intrinsics),gsplat=gsplat.__version__,
             groups=len(cameras),limit=limit)
    if tiered:
        tag['tiers']=[1,3,9,27,81]
    for k in output:
        d=dest/k
        d.mkdir(parents=True,exist_ok=True)
        receipt=d/'input.json'
        if receipt.is_file() and json.loads(receipt.read_text())!=tag:
            raise ValueError('changed rendering inputs')
        receipt.write_text(json.dumps(tag))
    def draw(P,Q,S,O,C,V):
        im,alpha,_=gsplat.rasterization(P,Q,S,O,C,V,K,640,480,packed=False,eps2d=.09,
              near_plane=.05,render_mode='RGB+ED',backgrounds=K.new_full((1,3),.05))
        return im,alpha
    log=[]
    with torch.inference_mode():
        empty=torch.zeros((1,480,640,4),device='cuda')
        for j,i in enumerate(FRAMES):
            if not np.isfinite(X[i]).all():
                for k in output:
                    write(dest/k,i,empty,empty[...,:1])
                continue
            V=torch.as_tensor(np.linalg.inv(X[i]),device='cuda',dtype=torch.float32)[None]
            layers=source_layers(cameras,offsets,X[i],limit)
            def cat(v):
                return torch.cat([v[a:b] for _,a,b,_ in layers])
            weights=torch.cat([o[a:b]*w for _,a,b,w in layers])
            near=draw(cat(p),cat(q),cat(s),weights,cat(c),V)
            allmap=draw(p,q,s,o,c,V)
            mixed=combine(*allmap,*near)
            if tiered:
                mixed=allmap
                for tier in reversed(list(rank_blocks(cameras,X[i],offsets))):
                    def collect(v):
                        return torch.cat([v[a:b] for _,a,b in tier])
                    band=draw(*(collect(v) for v in (p,q,s,o,c)),V)
                    mixed=combine(*mixed,*band)
            write(dest/variant,i,*mixed)
            if static:
                write(dest/(variant+'_union'),i,*allmap)
            if local:
                write(dest/(variant+'_only'),i,*near)
            log.append([i,*(v[0] for v in layers),len(weights),int((near[1]>=.5).sum())])
            if j%100==0:
                print(variant,j,len(weights),flush=True)
    if len(log)!=1270:
        raise ValueError('lost view')
    with (dest/variant/'selection.csv').open('w') as f:
        csv.writer(f).writerows(log)
    for k in output:
        (dest/k/'rendered.json').write_text(json.dumps(dict(tag,points=len(p),queries=1275,missing=5),indent=2))
    print('sealed',output,len(p),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('field','views','intrinsics','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('variant')
    p.add_argument('--old-ledger',type=Path)
    p.add_argument('--track',type=Path)
    p.add_argument('--static',action='store_true')
    p.add_argument('--local',action='store_true')
    p.add_argument('--tiered',action='store_true')
    p.add_argument('--limit',type=int,default=3)
    run(**vars(p.parse_args()))
