"""Optimize permanent source maps on allowed RGB-D only. Sealed weights precede query cameras."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch

from experiments.v3j_protocol import verify,keep,lap
from experiments.v3i_map import package,ledger_input
from splatgain.v3j_update import SurfaceUpdate,move,utility


class Packets:
    def __init__(self,root,work):
        self.meta,rows=verify(root)
        self.hashes={int(r['id']):r['sha'] for r in rows}
        self.root=root
        self.folder=work/'pack'
        stats=json.loads((self.folder/'sealed.json').read_text())
        self.ids,self.offsets,rec=ledger_input(work/'ledger')
        if (stats['inputs']!=self.meta['inputs'] or stats['track']!=self.meta['poses'] or
                self.ids!=keep(self.meta['fold'])[1::3] or rec['points']!=stats['points']):
            raise ValueError('incorrect inputs')
        with np.load(root/'track.npz') as f:
            self.poses=dict(zip(f['ids'],f['poses'],strict=True))
        self.cams=np.stack([self.poses[i] for i in self.ids])
        K=np.load(root/'K.npy').copy()
        K[:2]/=2
        self.K=torch.as_tensor(K,dtype=torch.float32,device='cuda')[None]

    def get(self,j,training):
        with np.load(self.folder/f'{j}.npz') as p:
            data=[p[k] for k in ('points','feat','grid','alternative','source')]
            if p['ids'][0]!=self.ids[j] or not set(p['ids'])<=set(self.poses):
                raise ValueError('source mismatch')
            if not training:
                return data,None
            i=int(p['witness'][0])
            if i in p['ids'] or lap(i)==lap(self.ids[j]) or i not in self.hashes:
                raise ValueError('training witness is a source or unavailable')
        from lz4.frame import decompress
        b=decompress((self.root/'frames'/str(i)).read_bytes())
        if sha256(b).hexdigest()!=self.hashes[i]:
            raise ValueError('training witness digest')
        rgb=np.frombuffer(b,'u1',count=640*480*3).reshape(480,640,3)[::2,::2].copy()
        z=np.frombuffer(b,'<u2',offset=640*480*3).reshape(480,640)[::2,::2].astype('f')*.001
        return data,(np.linalg.inv(self.poses[i]).astype('f'),rgb,z)

    def stream(self,order,training):
        with ThreadPoolExecutor(2) as threads:
            for start in range(0,len(order),12):
                batch=order[start:start+12]
                for j,(data,target) in zip(batch,threads.map(lambda i:self.get(i,training),batch),strict=True):
                    yield int(j),data,target


def predict(net,block,T,training):
    p,x,index,alt,source=[torch.as_tensor(v,device='cuda') for v in block]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        step,a=net(x.float(),index.long())
    updated=move(p,alt,torch.as_tensor(T,dtype=torch.float32,device='cuda'),source>=0,step,a,training)
    return updated,step,a


def render(p,V,K):
    import gsplat
    im,alpha,_=gsplat.rasterization(p[:,:3].contiguous(),p[:,3:7].contiguous(),p[:,7:10].exp(),
        p[:,10].sigmoid(),p[:,11:14].contiguous(),V[None],K,320,240,near_plane=.05,
        eps2d=.09,packed=False,backgrounds=K.new_full((1,3),.05),render_mode='RGB+ED')
    return im[0],alpha[0]


def fit(data,net,out,seed,limit):
    order=np.random.default_rng(seed).permutation(len(data.ids))
    if limit:
        order=order[:limit]
    rate=.015 if net.route=='constant' else .000045
    opt=torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=.005,fused=True)
    history=[]
    for n,(j,block,target) in enumerate(data.stream(order,True)):
        opt.zero_grad(set_to_none=True)
        V,rgb,z=[torch.as_tensor(a,device='cuda') for a in target]
        p,twist,action=predict(net,block,data.cams[j],True)
        result,alpha=render(p,V,data.K)
        error=utility(result,alpha,rgb.float()/255.,z)
        penalty=.009*twist.tanh().square().mean()+.003*action.tanh().square().mean()
        loss=error+penalty
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append([error.item(),penalty.item(),norm.item()])
        if not n%100:
            print(net.route,'step',n,'metrics',np.mean(history[-100:],axis=0).tolist(),flush=True)
    if not np.isfinite(history).all() or not np.max(np.array(history)[:,2])>0:
        raise ValueError('no gradient')
    stats=dict(seed=seed,route=net.route,fold=data.meta['fold'],inputs=data.meta['inputs'],
        poses=data.meta['poses'],params=sum(p.numel() for p in net.parameters()),steps=len(order),
        order_hash=sha256(order.astype('<i8').tobytes()).hexdigest(),
        train_cost=float(np.mean(history,axis=0)[0]),gpu_peak_mib=round(torch.cuda.max_memory_allocated()/2**20,2))
    torch.save(dict(state=net.state_dict(),meta=stats),out/'model.tmp')
    (out/'model.tmp').replace(out/'model.pt')
    return stats


@torch.no_grad()
def persist(data,net,out,stats):
    net.eval()
    count=data.offsets[-1]
    points=np.empty((count,15),'f')
    choices=np.full(count,-1,'i1')
    shifts=[]
    motion=0.
    for j,block,_ in data.stream(list(range(len(data.ids))),False):
        p,step,action=predict(net,block,data.cams[j],False)
        result=p.cpu().numpy()
        a,b=data.offsets[j:j+2]
        if not np.isfinite(result).all() or (result[:,14]<1).any():
            raise ValueError('invalid map')
        points[a:b]=result
        restore=block[0][:,14]-result[:,14]
        chosen=np.where(action[:,0].cpu().numpy()>0,block[-1],-1)
        if not np.array_equal(restore,(chosen>=0).astype('f')):
            raise ValueError('bad source count')
        choices[a:b]=chosen
        shifts.append(step.tanh().cpu().numpy())
        motion+=np.linalg.norm(block[0][:,:3]-result[:,:3],axis=1).sum(dtype='d')
    np.savez(out/'choices.npz',rows=choices,twists=shifts)
    stats.update(revoked=int((choices>=0).sum()),movement_mm=motion*1000/count,
                 twist_mm=float(65*np.linalg.norm(np.array(shifts)[:,:3],axis=1).mean()),
                 sha=sha256((out/'model.pt').read_bytes()).hexdigest())
    package(out,points,data.offsets,data.cams,stats,net.route)


def run(root,work,route,seed,limit,out):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    data=Packets(root,work)
    out=out or work/'maps'/route
    out.mkdir(parents=True,exist_ok=True)
    net=SurfaceUpdate(route).cuda()
    if (out/'model.pt').exists():
        payload=torch.load(out/'model.pt',map_location='cuda',weights_only=True)
        net.load_state_dict(payload['state'])
        stats=payload['meta']
        if (stats['seed']!=seed or stats['route']!=route or stats['inputs']!=data.meta['inputs']
                or stats['poses']!=data.meta['poses'] or stats['steps']!=(limit or len(data.ids))):
            raise ValueError('stale model')
    else:
        stats=fit(data,net,out,seed,limit)
    if not limit and not (out/'done.json').exists():
        persist(data,net,out,stats)
    print('complete',stats,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('work',type=Path)
    parser.add_argument('route')
    parser.add_argument('--seed',type=int,default=11)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.limit and args.out is None:
        parser.error('separate smoke directory required')
    run(**vars(args))
