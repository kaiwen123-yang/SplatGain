"""Matched visibility experiment. Optimize only on two mapped traversals, freeze before rendering."""
from pathlib import Path
from argparse import ArgumentParser
from hashlib import sha256
import json
import numpy as np
import torch
from experiments.v3j_protocol import verify,keep,queries,lap
from experiments.v3j_render import encode
from experiments.v3h_render import digest
from experiments.v3i_view import CameraMap
from splatgain.v3j_visibility import Visibility,evidence,decide,RANKS
from splatgain.v3i_fusion import pose_cost


class SourceCamera:
    def __init__(self,root,work):
        self.info,rows=verify(root)
        self.hashes={int(r['id']):r['sha'] for r in rows}
        self.ids=keep(self.info['fold'])[1::3]
        self.labels=np.asarray([lap(i) for i in self.ids])
        self.frames=root/'frames'
        self.K=np.load(root/'K.npy')
        self.field=work/'maps/single/field.npz'
        self.extra=work/'maps/background.npz'
        self.map=CameraMap(self.field,self.extra,self.K,groups=len(self.ids))
        with np.load(root/'track.npz') as z:
            if not np.array_equal(z['poses'][1::3],self.map.poses):
                raise ValueError('misregistered cameras')

    @torch.no_grad()
    def layers(self,pose,blocked=0):
        import gsplat
        m=self.map
        distance=pose_cost(m.poses,pose)
        ranking=np.argsort(np.where(self.labels==blocked,np.inf,distance),kind='stable')
        idx=ranking[list(RANKS)]
        if np.any(self.labels[idx]==blocked):
            raise ValueError('unmatched camera set')
        V=torch.as_tensor(np.linalg.inv(pose),device='cuda',dtype=torch.float32)[None]
        factor=4 if blocked else 1
        K=m.K.clone()
        K[:,:2]/=factor
        if blocked:
            K[:,:2,2]+=.125
        def draw(p,mode,default):
            return gsplat.rasterization(*p,V,K,640//factor,480//factor,near_plane=.05,
                render_mode=mode,eps2d=.09/(factor*factor),packed=False,
                backgrounds=V.new_full((1,3),default))[:2]
        parts=[]
        for i in idx:
            l,h=m.offsets[i:i+2]
            im,alpha=draw([v[l:h] for v in m.p],'RGB+ED',0.)
            rgb=im[...,:3]
            mass=alpha
            a,b=m.sky[i:i+2]
            if b>a:
                proxy,beta=draw([v[a:b] for v in m.b],'RGB',0.)
                rgb=rgb+(1-alpha)*proxy
                mass=alpha+(1-alpha)*beta
            c=(rgb/mass.clamp_min(1.e-5)).clamp(0,1)
            w=torch.full_like(alpha,1./(1.+float(distance[i]-distance[idx[0]])/.12))
            parts.append(torch.cat([c,mass,im[...,3:],alpha,w],-1)[0])
        if blocked:
            fallback=None
        else:
            im,alpha=draw(m.p,'RGB+ED',.05)
            fallback=(im[0,...,:3],torch.where(alpha[0,...,0]>=.5,im[0,...,3],0.))
        return torch.stack(parts,2),fallback

    def witness(self,j):
        import lz4.frame
        i=self.ids[j]
        b=lz4.frame.decompress((self.frames/str(i)).read_bytes())
        if sha256(b).hexdigest()!=self.hashes[i]:
            raise ValueError('changed frame')
        rgb=np.frombuffer(b,'u1',count=921600).reshape(480,640,3)[1::4,1::4].copy()
        dep=np.frombuffer(b,'<u2',offset=921600).reshape(480,640)[1::4,1::4].astype('f')
        return torch.tensor(rgb,device='cuda').float()/255.,torch.tensor(dep,device='cuda')*.001


def fit(data,net,out):
    optimizer=torch.optim.AdamW(net.parameters(),lr=6.e-5,fused=True)
    stats=[]
    for step,j in enumerate(np.random.default_rng(11).permutation(len(data.ids))[:384]):
        rgb,z=data.witness(j)
        layers,_=data.layers(data.map.poses[j],data.labels[j])
        x,geom,color=evidence(layers)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=net(x)
        c,d,hit,visible=decide(layers,geom,color,a)
        valid=(z>0)&hit
        e=(z-d).abs()
        loss=(.5*e.clamp_max(1.)+.5*torch.sigmoid((e-.1)/.04))[valid].sum()/valid.sum().clamp_min(1)
        loss=loss+2*((c-rgb).square().mean(-1)*visible).mean()+.0005*a.float().square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        stats.append(loss.item())
        if not step%80:
            print('view',data.info['fold'],step,stats[-1],flush=True)
    meta=dict(fold=data.info['fold'],steps=len(stats),cost=float(np.mean(stats)),inputs=data.info['inputs'],isolated=net.isolated,
              params=sum(p.numel() for p in net.parameters()),seed=11,model=digest(data.field),bg=digest(data.extra))
    torch.save(dict(meta=meta,state=net.state_dict()),out/'view.tmp')
    (out/'view.tmp').replace(out/'view.pt')
    return meta


@torch.inference_mode()
def render(data,net,meta,views,dst):
    import gsplat
    X=np.load(views)
    fold=data.info['fold']
    arms=['view_local'] if net.isolated else ['consensus','view_attention']
    for arm in arms:
        (dst/arm).mkdir(exist_ok=True,parents=True)
    frames=queries(fold)
    missing=0
    for n,k in enumerate(frames):
        if not np.isfinite(X[k]).all():
            missing+=1
            for arm in arms:
                encode(dst/arm,k,np.zeros((480,640,3),'u1'),np.zeros((480,640),'f'))
            continue
        layers,(background,full)=data.layers(X[k])
        x,geom,color=evidence(layers)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            action=net(x)
        for arm,correction in zip(arms,(action,) if net.isolated else (None,action),strict=True):
            c,d,hit,visible=decide(layers,geom,color,correction)
            rgb=(torch.where(visible[...,None],c,background)*255).clamp(0,255).round().byte()
            z=torch.where(hit,d,full)
            encode(dst/arm,k,rgb.cpu().numpy(),z.cpu().numpy())
        if not n%100:
            print('rendered',fold,n,flush=True)
    for arm in arms:
        state=dict(**meta,views=digest(views),arm=arm,track=data.info['poses'],K=data.info['intrinsics'],
                   gsplat=gsplat.__version__,queries=len(frames),missing=missing,
                   points=len(data.map.p[0]),extra_points=len(data.map.b[0]))
        (dst/arm/'rendered.json').write_text(json.dumps(state,indent=2))


def run(root,work,out,views,dst,isolated=False):
    torch.set_num_threads(1)
    torch.manual_seed(11)
    data=SourceCamera(root,work)
    net=Visibility(isolated=isolated).cuda()
    out.mkdir(exist_ok=True,parents=True)
    if (out/'view.pt').exists():
        rec=torch.load(out/'view.pt',map_location='cuda',weights_only=True)
        meta=rec['meta']
        if (meta['model']!=digest(data.field) or meta['bg']!=digest(data.extra)
                or meta.get('isolated',False)!=isolated):
            raise ValueError('wrong inputs')
        net.load_state_dict(rec['state'])
    else:
        meta=fit(data,net,out)
    print('sealed',meta,flush=True)
    render(data,net.eval(),meta,views,dst)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','work','out','views','dst'):
        p.add_argument(k,type=Path)
    p.add_argument('--isolated',action='store_true')
    run(**vars(p.parse_args()))
