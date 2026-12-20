"""Matched appearance readout. Reuse the sealed Gaussian colour layer, never alter metric depth."""
import os,json,sys
from pathlib import Path
import numpy as np
import torch
import gsplat
from experiments.v3i_view import CameraMap
from experiments.v3i_render import source_layers
from experiments.v3h_render import digest,decode
from experiments.v3j_protocol import queries
from experiments.v3j_render import encode
from experiments.v3j_score import score


def radiance(m,T,rgb,z):
    V=torch.as_tensor(np.linalg.inv(T),device='cuda',dtype=torch.float32)[None]
    source=torch.tensor(rgb,device='cuda').float()/255.
    metric=torch.tensor(z,device='cuda')
    numerator=torch.zeros_like(source)
    norm=torch.zeros_like(metric)
    # Build a compact duplicate-free list of the three most relevant sources.
    for j,a,b,w in source_layers(m.poses,m.offsets,T,3):
        def project(field,l,h,mode):
            values=[x[l:h] for x in field]
            im,alpha,_=gsplat.rasterization(*values,V,m.K,640,480,packed=False,eps2d=.09,near_plane=.05,
                                              render_mode=mode)
            return im[0],alpha[0,:,:,0]
        pix,alpha=project(m.p,a,b,'RGB+ED')
        l,h=m.sky[j:j+2]
        if h>l:
            tex,mass=project(m.b,l,h,'RGB')
        else:
            tex=torch.zeros_like(source)
            mass=torch.zeros_like(metric)
        bg=(1.-alpha)*mass
        area=alpha+bg
        col=(pix[:,:,:3]+(1.-alpha[:,:,None])*tex)/area.clamp_min(.05)[:,:,None]
        # A measured layer far behind or in front cannot recolour another surface.
        compatible=torch.exp(-((pix[:,:,3]-metric).abs()/(.075+.015*metric)))
        support=alpha*torch.where(metric>0,compatible,1.)+bg*(1.-alpha)
        # Limit colour transfer when a high-opacity source disagrees strongly.
        diff=(col-source).abs().mean(2)
        weight=w*support*area/(1.+(diff/.22).square())
        norm+=weight
        numerator+=weight[:,:,None]*col
    value=(.55*source+numerator)/(.55+norm[:,:,None])
    return (value.clamp(0,1)*255).round().byte().cpu().numpy()


@torch.inference_mode()
def run(n,arm):
    r=Path(os.environ['COR'])
    base=r/f'maps/{n}'
    root=r/f'sg-v3k/center/splits/{n}'
    src=base/'vis'/arm
    name=arm+'_colour'
    dest=base/'vis'/name
    dest.mkdir(exist_ok=True,parents=True)
    measured=(dest/'summary.csv').is_file()
    if measured and all((dest/str(k)).is_file() for k in queries(n)):return
    info=json.loads((src/'rendered.json').read_text())
    field=base/'maps'/arm/'field.npz'
    bg=base/'maps/background.npz'
    q=root/'queries.npy'
    if (digest(q)!=info['views'] or digest(field)!=info['model'] or digest(bg)!=info['background']
            or info['fold']!=n):raise ValueError('mismatched inputs')
    views=np.load(q)
    geo=json.loads((root/'sealed.json').read_text())
    m=CameraMap(field,bg,np.load(root/'K.npy'),groups=geo['anchors'])
    for pos,k in enumerate(queries(n)):
        rgb,z=decode(src,k)
        if np.isfinite(views[k]).all():rgb=radiance(m,views[k],rgb,z)
        encode(dest,k,rgb,z)
        if not np.array_equal(z,decode(dest,k)[1]):raise ValueError('geometry changed')
        if pos%100==0:print(n,name,pos,flush=True)
    del m
    (dest/'rendered.json').write_text(json.dumps(dict(info,arm=name,colour_sources=3)))
    if not measured:score(base/'vis',r/'indoor_check_1219/reference',name)


if __name__=='__main__':
    torch.set_num_threads(1)
    for arm in ('trace','direct','split','pool'):run(int(sys.argv[1]),arm)
