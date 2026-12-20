"""Colour-only secondary splats for optically observed but depth-invalid texture.

The approximate range defines parallax only. These splats cannot write metric
depth, count as a surface hit, change the camera or enter the geometry solver.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from splatgain.v3i_fusion import back,world,pose_cost
from experiments.v3h_render import scene,digest,decode
from experiments.v3e_measure import FRAMES


def background(rgb,depth,K,T):
    """One camera-facing element per 8x8 cell, only where depth is missing."""
    h,w=depth.shape
    if h%8 or w%8 or rgb.shape!=(h,w,3):
        raise ValueError('expected a registered grid of complete 8x8 cells')
    small=cv2.resize(rgb,(w//8,h//8),interpolation=cv2.INTER_AREA)
    bad=(depth==0).astype('u1')
    invalid=cv2.resize(bad.astype('f'),(w//8,h//8),interpolation=cv2.INTER_AREA)
    v,u=np.nonzero(invalid>=.5)
    if not len(v):
        return np.empty((0,14),'f')
    # Approximate range borrowed only from this source. Do not report it as depth.
    if not np.any(depth):
        raise ValueError('no registered depth in source')
    _,labels=cv2.distanceTransformWithLabels(bad,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lookup=np.zeros(int(labels.max())+1,'f')
    lookup[labels[bad==0]]=depth[bad==0]*.001
    d=lookup[labels[8*v+4,8*u+4]].clip(.5,8.)
    xyz=world(back(np.c_[8*u+3.5,8*v+3.5],d,K),T)
    q=Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]
    scales=np.log((5.4*d/K[0,0])[:,None]*np.array([1.,1.,.15]))
    confidence=np.clip(.98*invalid[v,u],.01,.98)
    return np.column_stack((xyz,np.tile(q,(len(xyz),1)),scales,
                            np.log(confidence/(1.-confidence)),small[v,u]/255.)).astype('f')


def build(cache,sensors,track,out,*,anchors=None):
    import lz4.frame
    from hashlib import sha256
    cv2.setNumThreads(1)
    K=np.load(sensors/'K.npy')
    with (sensors/'list.csv').open() as stream:
        hashes={int(r['id']):r['sha'] for r in csv.DictReader(stream) if r['map']=='1'}
    with np.load(track) as z:
        cams=dict(zip(z['ids'],z['poses']))
    def get(i):
        packet=lz4.frame.decompress((cache/str(i)).read_bytes())
        if sha256(packet).hexdigest()!=hashes[i]:
            raise ValueError('source changed')
        rgb=np.frombuffer(packet,'u1',count=640*480*3).reshape(480,640,3)
        depth=np.frombuffer(packet,'<u2',offset=640*480*3).reshape(480,640)
        return background(rgb,depth,K,cams[i])
    keys=list(range(3,10204,8)) if anchors is None else anchors
    with ThreadPoolExecutor(4) as pool:
        blocks=list(pool.map(get,keys))
    ids=np.r_[0,np.cumsum([len(b) for b in blocks])]
    arr=np.concatenate(blocks)
    if not np.isfinite(arr).all() or int(ids[-1])!=len(arr):
        raise ValueError('invalid radiance layer')
    np.savez(out,center=arr[:,:3],quat=arr[:,3:7],log_scale=arr[:,7:10],
             opacity_logit=arr[:,10],rgb=arr[:,11:14],offsets=ids,anchors=np.stack([cams[i] for i in keys]))
    print('appearance splats',len(arr),flush=True)


def augment(field,proxy,views,Kfile,src,out):
    """Use the same pose selector. Blend the observed radiance under the nearest visible layer."""
    import gsplat
    import torch
    import lz4.frame
    torch.set_num_threads(1)
    meta=json.loads((src/'rendered.json').read_text())
    if digest(field)!=meta['model'] or digest(views)!=meta['views'] or digest(Kfile)!=meta['K']:
        raise ValueError('unpaired geometry')
    out.mkdir(exist_ok=False,parents=True)
    X=np.load(views)
    P,Q,S,O,C,_=scene(field)
    p,q,s,o,c,_=scene(proxy)
    K=torch.as_tensor(np.load(Kfile),device='cuda',dtype=torch.float32)[None]
    K[:,:2,2]+=.5
    with np.load(field) as z, np.load(proxy) as y:
        cams=z['anchors']
        if not np.array_equal(cams,y['anchors']):
            raise ValueError('sources do not match')
        starts=z['offsets']
        offsets=y['offsets']
    def image(V,field):
        color,opacity,_=gsplat.rasterization(*field,V,K,640,480,near_plane=.05,
                                            eps2d=.09,packed=False,render_mode='RGB')
        return color[0],opacity[0]
    with torch.inference_mode():
        for j,k in enumerate(FRAMES):
            rgb,z=decode(src,k)
            if np.isfinite(X[k]).all():
                V=torch.as_tensor(np.linalg.inv(X[k]),dtype=torch.float32,device='cuda')[None]
                i=int(pose_cost(cams,X[k]).argmin())
                a,b=starts[i:i+2]
                l,h=offsets[i:i+2]
                if h>l:
                    observed,support=image(V,[v[a:b] for v in (P,Q,S,O,C)])
                    extra,alpha=image(V,[v[l:h] for v in (p,q,s,o,c)])
                    base=torch.tensor(rgb,device='cuda',dtype=torch.float32)/255.
                    # Remove just the remaining background, then paint the uncertain layer.
                    value=base+alpha*(observed-base)+(1.-support)*extra
                    if not torch.isfinite(value).all():
                        raise ValueError('invalid appearance')
                    rgb=(value.clamp(0.,1.)*255).round().byte().cpu().numpy()
            (out/str(k)).write_bytes(lz4.frame.compress(rgb.tobytes()+z.tobytes()))
            if not j%200:
                print('colour',j,flush=True)
    meta.update(extra_points=len(p),proxy=digest(proxy),depth_source=src.name)
    (out/'rendered.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('build','augment'))
    ap.add_argument('files',nargs='+',type=Path)
    a=ap.parse_args()
    dict(build=build,augment=augment)[a.action](*a.files)
