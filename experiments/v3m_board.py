"""Revisit after a pose revision on a retained lap. Keep the withheld traversal sealed."""
from pathlib import Path
import os,sys,json
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from experiments.v3k_map import make,write
from experiments.v3j_fit import Packets
from experiments.v3k_budget import admit,LIMIT
from experiments.v3i_map import package
from experiments.v3m_stream import model,propose,change,measure
from experiments.v3h_stream_report import publish
from splatgain.v3l_learn import packet
from splatgain.v3_learn import composite

ARMS=('dual','mlp','direct','v3l','forced','mlpforced','directfixed','noaudit','oldsite','actor','mlpactor')
LIMITED=('dual','mlp','direct','v3l')


def apply_block(block,props,actions,sensor,do_review):
    points,ids,slots,alt,x,rev=block
    plan=dict(act=actions+1,revoke=actions==0,points=props[torch.arange(len(actions)),actions.clamp_min(0)])
    # Stage real changes, including source membership, before opening the review evidence.
    values=write(points,ids,slots,alt,plan,allow_skip=True)
    edited=actions>=0
    base=x['p']
    q=base.clone()
    q[edited]=plan['points'][edited]
    delta=change(measure(composite(base,sensor)[0],sensor),measure(composite(q,sensor)[0],sensor))
    undo=edited&(delta[:,1]>delta[:,0]+.0001)&do_review
    restored=ids[undo.numpy()]
    values[restored]=points[restored]
    kept=edited&~undo
    if not np.array_equal(values[ids[~kept.numpy()]],points[ids[~kept.numpy()]]):raise ValueError('bad undo')
    if not np.array_equal(values[ids,14],points[ids,14]-(kept&(actions==0)).numpy()):
        raise ValueError('source count')
    return values,undo


@torch.no_grad()
def build(n):
    torch.set_num_threads(1)
    r=Path(os.environ['COR'])
    l=Path(os.environ['LAST'])/'corridor'
    root=r/f'sg-v3k/center/splits/{n}'
    work=r/f'maps/{n}'
    limit=r/f'limit/{n}/maps'
    limit.mkdir(parents=True,exist_ok=True)
    if not (limit/'background.npz').exists():(limit/'background.npz').symlink_to(l/f'limit/{n}/maps/background.npz')
    data=Packets(root,work)
    with np.load(work/'selection.npz') as z:groups={k:z[k] for k in ['sites','old','review','diagnostic']}
    if (groups['review']==groups['diagnostic']).any():raise ValueError('diagnostic leakage')
    nets={k:model(k,11) for k in ['dual','mlp','v3l']}
    source={'forced':'dual','mlpforced':'mlp','oldsite':'dual','noaudit':'dual','actor':'dual','mlpactor':'mlp'}
    arms={k:source.get(k,k) for k in ARMS}
    final={k:np.empty((int(data.offsets[-1]),15),dtype='f') for k in arms}
    small={k:np.empty((LIMIT,15),dtype='f') for k in LIMITED}
    offsets=[0]
    admitted=sha256()
    with np.load(limit/'background.npz') as z:
        if not np.array_equal(z['anchors'],data.cams):raise ValueError('colour pose mismatch')
        extra=len(z['center'])
    saved={k:[] for k in arms}
    rolled={k:[] for k in arms}
    removed={k:[] for k in arms}

    def batch(j):
        with np.load(data.folder/f'{j}.npz') as p:
            if p['witness'][1]!=groups['review'][j] or groups['diagnostic'][j] in p['ids']:
                raise ValueError('wrong cross-view identities')
            allowed=admit(p['grid'],groups['sites'][j])
        return allowed,[make(data,j,sites=groups[key][j],review=True) for key in ('sites','old')]

    with ThreadPoolExecutor(2) as pool:
        for start in range(0,len(data.ids),6):
            for j,(allowed,blocks) in enumerate(pool.map(batch,range(start,min(start+6,len(data.ids)))),start):
                i0,i1=data.offsets[j:j+2]
                lo,hi=offsets[-1],offsets[-1]+len(allowed)
                if hi+extra>LIMIT or not np.isin(groups['sites'][j],allowed).all():raise ValueError('admission')
                offsets.append(hi)
                admitted.update(allowed.astype('<i8').tobytes())
                for old,pre in enumerate(blocks):
                    pts,ids,slots,alt,x,rev,witness=pre
                    f,props=packet(x,rev)
                    pred={}
                    feed={k:v.cuda() for k,v in f.items()}
                    for name in (['dual'] if old else nets):
                        pred[name]=tuple(v.cpu() for v in nets[name][0](feed)[:2])
                    planned={}
                    for key,net in arms.items():
                        if old!=(key=='oldsite'):continue
                        from splatgain.v3m_learn import decide
                        planned[key]=decide(f,pred.get(net),forced=key in ('v3l','forced','mlpforced','directfixed'),
                            sites='direct' if key in ('actor','mlpactor') else 'model')
                    for key,act in planned.items():
                        values,undo=apply_block(pre[:-1],props,act,witness,key!='noaudit')
                        final[key][i0:i1]=values
                        if key in LIMITED:
                            small[key][lo:hi]=values[allowed]
                            small[key][lo:hi,7:9]+=.5*np.log(len(values)/len(allowed))
                        saved[key].append((act+1).numpy().astype('i1'))
                        rolled[key].append(undo.numpy())
                        removed[key].append(np.where(((act==0)&~undo).numpy(),slots,-1).astype('i2'))
            if start%120==0:print(n,start,len(data.ids),flush=True)
    rows=[]
    for key,net in arms.items():
        where=work/'maps'/key
        where.mkdir(exist_ok=True,parents=True)
        plan=np.stack(saved[key])
        undo=np.stack(rolled[key])
        chosen=groups['old' if key=='oldsite' else 'sites']
        assert (plan>0).sum(1).max()<=64 and not np.any(undo&(plan==0))
        np.savez(where/'edit.npz',actions=plan,rolled=undo,withdrawals=removed[key],candidates=chosen)
        info=dict(fold=n,inputs=data.meta['inputs'],poses=data.meta['poses'],
                  sites=sha256(chosen.astype('<i8').tobytes()).hexdigest(),model=nets[net][1] if net in nets else '',
                  offered=64*len(plan),executed=int((plan>0).sum()),skipped=int(64*len(plan)-(plan>0).sum()),
                  rolled=int(undo.sum()),removed=int((np.stack(removed[key])>=0).sum()))
        package(where,final[key],data.offsets,data.cams,info,key)
        rows.append(dict(arm=key,**info))
        if key in LIMITED:
            tag='limit_'+key
            package(limit/tag,small[key][:offsets[-1]],offsets,data.cams,
                    dict(**info,ids=admitted.hexdigest(),extra_points=extra,limit=LIMIT),tag)
    publish(work,'decisions',rows)


if __name__=='__main__':build(int(sys.argv[1]))
