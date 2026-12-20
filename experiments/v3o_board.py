"""Variable surface write, independent witness review and exact UID control in a held lap."""
from hashlib import sha256
from pathlib import Path
import sys,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from lz4.frame import decompress
from experiments.v3m_board import Packets,make,write,package,publish,LIMIT,admit
from experiments.v3o_stream import name,model,propose,evidence,assess,COUPLED
from splatgain.real.sequence import Frame
from splatgain.v3_learn_data import visibility
from splatgain.v3o_groups import signals,prepare,materialize
from splatgain.v3o_pose import camera,trust

ARMS=('surface','direct','mlp','passive','early','shuffled','local','blind','pair','wait','mlpwait','directwait',*COUPLED)
LIMITED=('surface','direct','mlp','wait')


def witness(data,j,K):
    with np.load(data.folder/f'{j}.npz') as z:
        k=int(z['witness'][1])
        if k in z['ids']:raise ValueError('witness not independent')
    buf=decompress((data.root/'frames'/str(k)).read_bytes())
    if sha256(buf).hexdigest()!=data.hashes[k]:raise ValueError('wrong witness')
    rgb=np.frombuffer(buf,'u1',count=921600).reshape(480,640,3)[1::4,1::4].astype('f')/255.
    depth=np.frombuffer(buf,'<u2',offset=921600).reshape(480,640)[1::4,1::4].astype('f')*.001
    return Frame(str(k),k/30.,K,data.poses[k],rgb,depth)


def proposal_rgb(rendered,f,plan):
    owner=f['owner']
    ix=plan[owner.clamp_min(0)]+1
    ix[owner<0]=0
    return rendered[torch.arange(len(ix)),ix]


def execute(block,f,q,kinds,images,plan,arm,net,fr):
    pts,ids,slots,alternatives,x,rev,v,allp=block
    points,codes=materialize(f,q,kinds,plan)
    updated=write(pts,ids,slots,alternatives,dict(act=codes+1,points=points,revoke=codes==0),allow_skip=True)
    A=images[:,0]
    B=proposal_rgb(images,f,plan)
    moved=accepted=0
    if arm in COUPLED:
        delta,info=trust(v,B,x['cur']['T'].numpy(),fr.pose)
        accepted=info['admitted']
        moved=info['actual_mm']
        if accepted:
            v=visibility(allp,ids,camera(fr,delta))
            images=signals(v,allp,x,f['groups'],f['owner'],q,outputs=True)
            A=images[:,0]
            B=proposal_rgb(images,f,plan)
    keep,stats=assess(f,plan,evidence(f,v,A,B),net,arm)
    _,surviving=materialize(f,q,kinds,keep)
    rolled=(codes>=0)&(surviving<0)
    rollback=ids[rolled.numpy()]
    updated[rollback]=pts[rollback]
    assert np.array_equal(updated[ids[(surviving<0).numpy()]],pts[ids[(surviving<0).numpy()]])
    assert np.array_equal(updated[ids,14],pts[ids,14]-(surviving==0).numpy())
    if int((surviving>=0).sum())!=48:raise ValueError('wrong number retained')
    stats.update(writes=int((codes>=0).sum()),rolled=len(rollback),removed=int((surviving==0).sum()),
                 admitted=accepted,shift_mm=moved)
    for size in (1,2,3,4):
        stats[f'kept_{size*2}']=int(((keep>=0)&(f['weight']==size)).sum())
    return updated,keep,surviving,stats


@torch.no_grad()
def build(n,dense=False):
    methods=('dense','densemlp') if dense else ARMS
    limited=() if dense else LIMITED
    torch.set_num_threads(1)
    r=Path(os.environ['COR'])
    prev=Path(os.environ['PRIOR'])/'corridor'
    root=r/f'sg-v3k/center/splits/{n}'
    work=r/f'maps/{n}'
    limit=r/f'limit/{n}/maps'
    limit.mkdir(parents=True,exist_ok=True)
    if not (limit/'background.npz').exists():(limit/'background.npz').symlink_to(prev/f'limit/{n}/maps/background.npz')
    with np.load(prev/f'maps/{n}/pairs.npz') as z:sites,sources=z['ids'],z['sources']
    data=Packets(root,work)
    Kmat=np.load(root/'K.npy')
    Kmat[:2,2]-=1
    Kmat[:2]/=4
    with np.load(limit/'background.npz') as z:
        assert np.array_equal(z['anchors'],data.cams)
        extra=len(z['center'])
    nets={name(a):None for a in methods}
    for key in nets:nets[key]=model(key,11)
    final={a:np.empty((int(data.offsets[-1]),15),'f') for a in methods}
    small={a:np.empty((LIMIT,15),'f') for a in limited}
    audit={a:[] for a in methods}
    traces={a:[] for a in methods}
    offsets=[0]
    deposit=sha256()
    def payload(j):
        with np.load(data.folder/f'{j}.npz') as z:slot=admit(z['grid'],sites[j])
        block=make(data,j,sites=sites[j],review=True,with_field=True)
        _,_,_,_,x,rev,v,field=block
        f,q,k=prepare(field,x,rev,sources[j])
        return block,slot,f,q,k
    with ThreadPoolExecutor(2) as pool:
        for start in range(0,len(sites),4):
            for j,(block,slot,f,q,k) in enumerate(pool.map(payload,range(start,min(start+4,len(sites)))),start):
                _,ids,slots,_,x,rev,v,field=block
                a,b=data.offsets[j:j+2]
                lo,hi=offsets[-1],offsets[-1]+len(slot)
                if hi+extra>LIMIT or not np.isin(ids,slot).all():raise ValueError('budget')
                deposit.update(slot.astype('<i8').tobytes())
                offsets.append(hi)
                for singleton in ([False] if dense else [False,True]):
                    if singleton:f,q,k=prepare(field,x,rev,sources[j],True)
                    proposals={m:propose(f,nets[name(m)][0],m) for m in methods if (m=='pair')==singleton}
                    images=signals(v,field,x,f['groups'],f['owner'],q,outputs=True)
                    second=witness(data,j,Kmat)
                    for arm,decision in proposals.items():
                        state,kept,active,counts=execute(block,f,q,k,images,decision,arm,nets[name(arm)][0],second)
                        final[arm][a:b]=state
                        if arm in limited:
                            small[arm][lo:hi]=state[slot]
                            small[arm][lo:hi,7:9]+=.5*np.log(len(state)/len(slot))
                        audit[arm].append((decision.numpy().astype('i1'),kept.numpy().astype('i1'),
                            f['weight'].numpy().astype('i1'),f['owner'].numpy().astype('i2'),
                            np.where(active.numpy()==0,slots,-1).astype('i2')))
                        traces[arm].append(counts)
            if not start%80:print(n,start,len(sites),flush=True)
    rows=[]
    for arm in methods:
        d=work/'maps'/arm
        d.mkdir(exist_ok=True,parents=True)
        actions,kept,w,owner,withdrawn=map(np.stack,zip(*audit[arm],strict=True))
        np.savez_compressed(d/'edit.npz',actions=actions,kept=kept,weights=w,owner=owner,withdrawn=withdrawn)
        assert ((w*(kept>=0)).sum(1)==24).all()
        src_hash=sha256(sites.astype('<i8').tobytes()+sources.astype('<i8').tobytes()).hexdigest()
        info=dict(fold=n,inputs=data.meta['inputs'],poses=data.meta['poses'],sites=src_hash,
                model=nets[name(arm)][1],membership=sha256(owner.tobytes()).hexdigest(),retained=48*len(kept),
                **{key:sum(r[key] for r in traces[arm]) for key in traces[arm][0]})
        package(d,final[arm],data.offsets,data.cams,info,arm)
        rows.append(dict(arm=arm,**info))
        if arm in limited:
            tag='limit_'+arm
            package(limit/tag,small[arm][:offsets[-1]],offsets,data.cams,
                    dict(**info,ids=deposit.hexdigest(),extra_points=extra,limit=LIMIT),tag)
    publish(work,'dense_decisions' if dense else 'decisions',rows)


if __name__=='__main__':build(int(sys.argv[1]),'--dense' in sys.argv)
