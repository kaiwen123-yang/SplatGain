"""Offline two-source decision, held-sensor veto and closed transaction on both rows."""
import os,sys
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from experiments.v3m_board import Packets,make,write,package,publish,LIMIT,admit
from experiments.v3n_stream import network,backbone,policy,select,verify_actions,accept
from experiments.v3m_stream import change
from experiments.v3m_labels import measure
from experiments.v3n_coupled import VARIANTS,profile,refine
from splatgain.v3n_joint import prepare,observe,materialize

ARMS=('joint','mlp','analytic','previous','additive','short','nointeraction','shuffled',
      'free','mlpfree','analyticfree','noroll','analyticnoroll',*VARIANTS)
LIMITED=('joint','mlp','analytic','previous')


def transaction(block,f,table,renders,choice,arm,late=None):
    pts,idx,slots,alt,x,rev,v,field=block
    groups=verify_actions(choice,f)
    q,kinds=materialize(table,choice)
    state=write(pts,idx,slots,alt,dict(act=kinds+1,revoke=kinds==0,points=q))
    obs=renders[torch.arange(204),(choice+1).repeat_interleave(2)]
    before=renders[:,0]
    delta=change(measure(before,v),measure(obs,v)).view(102,2,2).sum(1)
    kept,stats=accept(arm,choice,delta)
    cont=dict(shift_mm=0.,turn_deg=0.,plane_mm=0.,pose_response_mm=0.,reranked=0,moved=0)
    if arm in VARIANTS or late is not None:
        # The fitted witness pose is a nuisance variable. Keep the registered global cameras fixed.
        P,m=profile(x,v,before,obs,table,choice,arm)
        if late is not None and not arm.endswith('base'):
            from splatgain.v3n_review import revise
            old=refine(P,m,table,choice,delta)[0]
            # One held sensor for this offline block, not two TUM sensor updates.
            delta=revise(late,f,choice,2.*delta)-delta
        kept,_,updated,cont=refine(P,m,table,choice,delta)
        if late is not None:
            cont['review_changed']=0 if arm.endswith('base') else int(((old>=0)&(kept<0)).sum())
        amended,_=materialize(updated,kept)
        active=idx[(kept>=0).repeat_interleave(2).numpy()]
        state[active,:3]=amended[(kept>=0).repeat_interleave(2),:3].numpy()
    rollback=(choice>=0)&(kept<0)
    gone=idx[rollback.repeat_interleave(2).numpy()]
    state[gone]=pts[gone]
    _,actions=materialize(table,kept)
    if not np.array_equal(state[gone],pts[gone]) or not np.array_equal(state[idx,14],pts[idx,14]-(actions==0).numpy()):
        raise ValueError('wrong source state')
    if not arm.endswith(('free','noroll')) and int((actions>=0).sum())!=48:raise ValueError('unequal commitment')
    return state,kept,actions,cont


@torch.no_grad()
def run(n,late=False):
    from experiments.v3n_stream import SECOND
    methods=tuple(SECOND) if late else ARMS
    torch.set_num_threads(1)
    cor=Path(os.environ['COR'])
    root=cor/f'sg-v3k/center/splits/{n}'
    work=cor/f'maps/{n}'
    limit=cor/f'limit/{n}/maps'
    limit.mkdir(exist_ok=True,parents=True)
    if not (limit/'background.npz').exists():
        (limit/'background.npz').symlink_to(Path(os.environ['PREV'])/f'corridor/limit/{n}/maps/background.npz')
    with np.load(work/'pairs.npz') as z:sites,src,geo=(z[q] for q in ('ids','sources','geometry'))
    data=Packets(root,work)
    with np.load(limit/'background.npz') as z:
        assert np.array_equal(z['anchors'],data.cams)
        extra=len(z['center'])
    names=list(dict.fromkeys(backbone(k) for k in methods))
    nets={k:network(k,11) for k in names}
    outputs={k:np.empty((data.offsets[-1],15),'f') for k in methods}
    compact={k:np.empty((LIMIT,15),'f') for k in LIMITED}
    audit={k:[] for k in methods}
    book={k:[] for k in methods}
    offsets=[0]
    admit_hash=sha256()
    def payload(j):
        with np.load(data.folder/f'{j}.npz') as z:subset=admit(z['grid'],sites[j])
        block=make(data,j,sites=sites[j],review=True,with_field=True)
        pts,idx,slots,alt,x,rev,v,field=block
        f,table=prepare(field,x,rev,src[j],geo[j])
        return block,subset,f,table
    with ThreadPoolExecutor(2) as pool:
        for start in range(0,len(sites),4):
            for j,(block,subset,f,table) in enumerate(pool.map(payload,range(start,min(len(sites),start+4))),start):
                pts,idx,slots,alt,x,rev,v,field=block
                a,b=data.offsets[j:j+2]
                u,t=offsets[-1],offsets[-1]+len(subset)
                if t+extra>LIMIT or not np.isin(idx,subset).all():raise ValueError('budget')
                offsets.append(t)
                admit_hash.update(subset.astype('<i8').tobytes())
                choices={k:select(policy(k,nets[k][0],f,x,rev),f['valid']) for k in names}
                # Do not use the second witness until every proposal is fixed.
                stack=torch.cat([x['p'].view(102,1,2,19),table],1)
                images=observe(field,x,stack,v,outputs=True)
                for arm in methods:
                    plan=choices[backbone(arm)]
                    state,kept,codes,cont=transaction(block,f,table,images,plan,arm,nets[backbone(arm)][0] if late else None)
                    outputs[arm][a:b]=state
                    if arm in LIMITED:
                        compact[arm][u:t]=state[subset]
                        compact[arm][u:t,7:9]+=.5*np.log(len(state)/len(subset))
                    audit[arm].append((plan.numpy().astype('i1'),kept.numpy().astype('i1'),
                           np.where(codes.numpy()==0,slots,-1).astype('i2')))
                    book[arm].append(cont)
            if not start%80:print(n,start,len(sites),flush=True)
    fingerprint=sha256(sites.astype('<i8').tobytes()+src.astype('<i8').tobytes()).hexdigest()
    receipts=[]
    for arm in methods:
        stage,keep,restores=map(np.stack,zip(*audit[arm],strict=True))
        folder=work/'maps'/arm
        folder.mkdir(exist_ok=True,parents=True)
        np.savez(folder/'edit.npz',planned=stage,kept=keep,removed=restores)
        assert ((stage>=0).sum(1)==32).all() and not np.any((keep>=0)&(keep!=stage))
        info=dict(fold=n,inputs=data.meta['inputs'],poses=data.meta['poses'],pairs=fingerprint,
            model=nets[backbone(arm)][1],writes=int((stage>=0).sum()*2),
            rolled=int(((keep<0)&(stage>=0)).sum()*2),retained=int((keep>=0).sum()*2),
            shared_fit=int((keep==16).sum()),removed=int((restores>=0).sum()),
            **{key:float(np.mean([v[key] for v in book[arm]])) for key in book[arm][0]})
        package(folder,outputs[arm],data.offsets,data.cams,info,arm)
        receipts.append(dict(arm=arm,**info))
        if arm in LIMITED:
            tag='limit_'+arm
            package(limit/tag,compact[arm][:offsets[-1]],offsets,data.cams,
                  dict(**info,ids=admit_hash.hexdigest(),extra_points=extra,limit=LIMIT),tag)
    publish(work,'revisit' if late else 'transactions',receipts)


if __name__=='__main__':run(int(sys.argv[1]),'--review' in sys.argv)
