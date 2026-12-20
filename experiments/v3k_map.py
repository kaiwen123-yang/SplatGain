"""Apply frozen, separate site/action predictions and direct controls to the same 3D candidates."""
from pathlib import Path
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from experiments.v3j_fit import Packets
from experiments.v3i_apply import select_sites
from experiments.v3i_map import package
from experiments.v3h_stream_report import read
from experiments.v3h_render import digest
from splatgain.v3_learn_data import visibility
from splatgain.v3j_learn import prepare
from splatgain.v3k_learn import Policy,combine
from splatgain.real.sequence import Frame


def weights(models,manifest,label):
    f=models/(label+'_11')/'model.pt'
    row,=[r for r in read(manifest) if r['arm']==label and r['seed']=='11']
    if digest(f)!=row['model']:raise ValueError('wrong seed or model')
    chk=torch.load(f,weights_only=True,map_location='cpu',mmap=True)
    net=Policy(**chk['cfg']['network'])
    net.load_state_dict(chk['state'])
    return net.cuda().eval(),row['model']


def make(data,index,*,sites=None,review=False,with_field=False):
    import lz4.frame
    i=data.ids[index]
    with np.load(data.folder/f'{index}.npz') as q:
        if q['ids'][0]!=i or not set(q['ids'])<=set(data.poses):
            raise ValueError('unregistered candidate')
        points=q['points']
        alt=q['alternative']
        slots=q['source']
        raw=q['weight']
        w=raw[slots.clip(min=0),np.arange(len(points))]/raw.sum(0)
        if ((slots>=0)&(w<=0)).any():raise ValueError('not a contributor')
        physical=q['tag']
        if review:
            first,second=map(int,q['witness'])
            if first==second or not {first,second}.isdisjoint(set(q['ids'])):
                raise ValueError('witness is a contributor')
    T=data.cams[index]
    with np.load(data.folder.parent/'ledger'/f'{i}.npz') as ledger:
        grid=ledger['pixels'][0]
        K=ledger['K']
        previous=ledger['old'][:,:3]@T[:3,:3].T+T[:3,3]
    n=points[:,14]
    eligible=slots>=0
    difference=points[:,:3]-previous
    if not np.array_equal(eligible,n>1):raise ValueError('source count mismatch')
    rev=np.column_stack([difference,alt[:,:3]-points[:,:3],alt[:,3:]-points[:,11:14],
        eligible,np.linalg.norm(difference,axis=1)>1.e-5,w*eligible]).astype('f')
    uv=np.c_[grid%640,grid//640]
    chosen=select_sites(rev,(physical>=2).sum(0),uv) if sites is None else sites
    if len(np.unique(chosen))!=204:raise ValueError('duplicate site')
    axes=Rotation.from_quat(points[:,[4,5,6,3]]).as_matrix()
    p=torch.from_numpy(np.column_stack([points[:,:3],axes.reshape(-1,9),points[:,7:14]]).astype('f'))
    kk=K.copy()
    kk[:2,2]-=1
    kk[:2]/=4
    def view(k):
        buf=lz4.frame.decompress((data.root/'frames'/str(k)).read_bytes())
        if sha256(buf).hexdigest()!=data.hashes[k]:raise ValueError('sensor mismatch')
        rgb=np.frombuffer(buf,'u1',count=921600).reshape(480,640,3)[1::4,1::4].astype('f')/255.
        z=np.frombuffer(buf,'<u2',offset=921600).reshape(480,640)[1::4,1::4].astype('f')*.001
        return visibility(p,chosen,Frame(str(k),k/30.,kk,data.poses[k],rgb,z))
    meta=np.stack([~eligible,np.log1p(n),np.where(eligible,w,1.)],1)[chosen]
    x=dict(p=p[chosen],ids=torch.from_numpy(chosen),meta=torch.tensor(meta,dtype=torch.float32),
           cur=view(i),old=view(first if review else i-3))
    block=points,chosen,slots[chosen],alt[chosen],x,torch.from_numpy(rev[chosen])
    if with_field and review:return (*block,view(second),p)
    return (*block,view(second)) if review else block


def write(points,chosen,slots,alt,plan,*,allow_skip=False):
    selected=plan['act'].cpu().numpy()>0
    revoke=plan['revoke'].cpu().numpy()
    if (selected.sum()>64 or (not allow_skip and selected.sum()!=64) or np.any(revoke&~selected)
            or np.any(slots[revoke]<0)):
        raise ValueError('bad budget or rollback')
    values=plan['points'].cpu().numpy()
    out=points.copy()
    ids=chosen[selected]
    out[ids,:3]=values[selected,:3]
    out[ids,7:14]=values[selected,12:19]
    removed=chosen[revoke]
    out[removed,:3]=alt[revoke,:3]
    out[removed,11:14]=alt[revoke,3:]
    out[removed,14]-=1.
    if (out[:,14]<1).any() or not np.isfinite(out).all():
        raise ValueError('last source or nonfinite value')
    return out


@torch.no_grad()
def build(root,work,models,manifest,out,variants):
    torch.set_num_threads(1)
    data=Packets(root,work)
    learned={k:weights(models,manifest,k) for k in ('split','mlp')}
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
                    key='mlp' if name=='mlp' else 'split'
                    mode='both' if name in ('mlp','split') else name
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
                  model='' if key=='direct' else learned['mlp' if key=='mlp' else 'split'][1],
                  edited=int((label>0).sum()),restore=int((label==1).sum()),narrow=int((label==2).sum()),
                  broaden=int((label==3).sum()),refit=int((label==4).sum()))
        package(dest,arrays[key],data.offsets,data.cams,info,key)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','work','models','manifest','out'):p.add_argument(k,type=Path)
    p.add_argument('variants',nargs='+',choices=['split','mlp','direct','tied','site','act'])
    build(**vars(p.parse_args()))
