"""Exploratory, source-only independent review on identical direct and learned proposals.

For each group use a second non-contributing observation from a retained traversal.
No held-lap poses or images. Never replace a pre-registered result in place.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
from hashlib import sha256
import torch
import numpy as np
from splatgain.v3j_update import SurfaceUpdate,move,utility
from experiments.v3j_fit import Packets,predict,render
from experiments.v3j_protocol import lap
from experiments.v3i_map import package


def numerical(block,pose,training_camera,K):
    # Same initial state, one pass through one supervision camera, no shared parameters.
    p,_,_,alt,source=[torch.as_tensor(a,device='cuda') for a in block]
    V,rgb,z=[torch.as_tensor(a,device='cuda') for a in training_camera]
    step=torch.zeros(6,device='cuda',requires_grad=True)
    action=torch.zeros(len(p),7,device='cuda',requires_grad=True)
    T=torch.as_tensor(pose,device='cuda',dtype=torch.float32)
    proposed=move(p,alt,T,source>=0,step,action)
    im,alpha=render(proposed,V,K)
    loss=utility(im,alpha,rgb.float()/255.,z)
    g,h=torch.autograd.grad(loss,[step,action])
    # Trust region in physical units is shared with the learned parameterization.
    return -.25*g/(g.abs()+1.e-6),-.25*h/(h.abs()+1.e-7)


def cost(p,V,K,rgb,depth):
    xyz=p[:,:3]@V[:3,:3].T+V[:3,3]
    uv=xyz[:,:2]/xyz[:,2:].clamp_min(.1)*K.diagonal()[:2]+K[:2,2]
    x,y=uv.round().long().T
    good=(x>=1)&(x<639)&(y>=1)&(y<479)&(xyz[:,2]>.1)
    x=x.clamp(1,638)
    y=y.clamp(1,478)
    truth=depth[y,x]
    delta=abs(truth-xyz[:,2])
    # A nearer measured blocker cannot verify the hidden surface.
    ok=good&(truth>.29)&(xyz[:,2] <= truth+.18)
    appearance=abs(p[:,11:14]-rgb[y,x]).mean(1)
    return delta.clamp_max(.35)+.06*appearance,ok


def review(base,alt,T,source,t,a,V,K,rgb,z):
    avail=source>=0
    plain=move(base,alt,T,avail,t,a,False)
    alternative=torch.cat([alt[:,:3],base[:,3:11],alt[:,3:],base[:,14:]],1)
    c0,v0=cost(base,V,K,rgb,z)
    c1,v1=cost(alternative,V,K,rgb,z)
    c2,v2=cost(plain,V,K,rgb,z)
    retract=avail&v0&v1&(c1+.002<c0)&(~v2|(c1<c2))
    use=v0&v2&(c2+.003<c0)&~retract
    result=torch.where(use[:,None],plain,base)
    alternative[:,14]-=avail.float()
    result=torch.where(retract[:,None],alternative,result)
    if (result[:,14]<1).any() or not torch.isfinite(result).all():
        raise ValueError('bad vote or state')
    return result,int(use.sum()),int(retract.sum())


def validation(data,j):
    from lz4.frame import decompress
    with np.load(data.folder/f'{j}.npz') as rec:
        i,v=map(int,rec['witness'])
        if i==v or v in rec['ids'] or lap(v)==lap(data.ids[j]) or v not in data.hashes:
            raise ValueError('bad review identity')
    raw=decompress((data.root/'frames'/str(v)).read_bytes())
    if sha256(raw).hexdigest()!=data.hashes[v]:
        raise ValueError('wrong view')
    x=np.frombuffer(raw,'u1',count=921600).reshape(480,640,3).astype('f')/255.
    d=np.frombuffer(raw,'<u2',offset=921600).reshape(480,640).astype('f')*.001
    return [torch.as_tensor(m,dtype=torch.float32,device='cuda')
            for m in [np.linalg.inv(data.poses[v]),np.load(data.root/'K.npy'),x,d]]


def run(root,work,out):
    torch.set_num_threads(1)
    data=Packets(root,work)
    chk=torch.load(out/'joint/model.pt',map_location='cuda',weights_only=True)
    if chk['meta']['inputs']!=data.meta['inputs'] or chk['meta']['poses']!=data.meta['poses']:
        raise ValueError('wrong weights')
    net=SurfaceUpdate().cuda().eval()
    net.load_state_dict(chk['state'])
    total=data.offsets[-1]
    routes=['numeric','checked_numeric','checked_joint']
    maps={k:np.empty((total,15),'f') for k in routes}
    choices={k:np.full(total,-1,'i1') for k in routes}
    reports={k:np.zeros(2,'i8') for k in routes}
    for j,block,target in data.stream(list(range(len(data.ids))),True):
        step,act=numerical(block,data.cams[j],target,data.K)
        with torch.no_grad():
            base,_,_,alt,source=[torch.as_tensor(a,device='cuda') for a in block]
            T=torch.as_tensor(data.cams[j],dtype=torch.float32,device='cuda')
            _,t,a=predict(net,block,data.cams[j],False)
            check=validation(data,j)
            lo,hi=data.offsets[j:j+2]
            for key in routes:
                if key=='numeric':
                    value=move(base,alt,T,source>=0,step,act,False)
                    use,retract=len(base),0
                else:
                    tau,Y=(step,act) if key=='checked_numeric' else (t,a)
                    value,use,retract=review(base,alt,T,source,tau,Y,*check)
                maps[key][lo:hi]=value.cpu().numpy()
                revoked=(base[:,14]>value[:,14]).cpu().numpy()
                if (block[-1][revoked]<0).any():
                    raise ValueError('inactive withdrawal')
                choices[key][lo:hi]=np.where(revoked,block[-1],-1)
                reports[key]+=[use,retract]
        if not j%100:
            print(j,reports,flush=True)
    for key in routes:
        folder=out/key
        folder.mkdir(exist_ok=True)
        np.savez(folder/'choices.npz',rows=choices[key])
        stats=dict(fold=data.meta['fold'],poses=data.meta['poses'],inputs=data.meta['inputs'],
                   used=int(reports[key][0]),review_withdraw=int(reports[key][1]),
                   revoked=int((choices[key]>=0).sum()))
        package(folder,maps[key],data.offsets,data.cams,stats,key)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','work','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
