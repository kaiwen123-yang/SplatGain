"""Learn the actual two-observation review. Alternatives and future images are labels only."""
from pathlib import Path
import sys
import numpy as np
import torch,cv2
from experiments.v3p_protocol import TRAIN,DATA,PUB,get,sequence,read,publish,atomic,ingest
from experiments.v3p_act import cached,apply,decide,evaluate_first,review,exposed
from experiments.v3k_forks import panel
from experiments.v3m_labels import measure,effect,losses
from experiments.v3o_overlap import additional
from experiments.v3o_matched import request
from experiments.v3h_learn_pair_render import image
from splatgain.v3p_rays import G,K,BIRTH,camera
from splatgain.v3p_solve import select,realize
from splatgain.v3_learn_data import packed


def support(state,x,later):
    h={}
    for k,_,xy,v in panel(state,x,later,(4,8)):
        # Repeated nearest-neighbour stencils do not receive duplicate credit in the target.
        key=v['uv'][...,0].long()+160*v['uv'][...,1].long()
        active=v['inside'].bool()
        _,first=np.unique(key[active].numpy(),return_index=True)
        m=torch.zeros_like(active).flatten()
        m[torch.where(active.flatten())[0][first]]=True
        h[k]=(xy,dict(v,inside=m.reshape_as(active)))
    return h


def rollout(state,p,plan,par,later,views,others,frozen=False,force=None):
    out=realize(p,plan,par,frozen,force)
    return replay(state,p,out,later,views,others)


def replay(state,p,out,later,views,others):
    """Replay the actual edit, including nonlinear parent and child shifts."""
    current=apply(state,p.x,out)
    results=[]
    ids=p.x['ids'].numpy()
    moves=np.zeros(len(ids),int)
    born=written=0
    first=camera(later[0],out['delta'])
    n0=len(state.counts)
    child_hits=0
    for h,fr in enumerate(later,1):
        if h in views:
            xy,v=views[h]
            results.append(measure(image(packed(current.field),fr,xy,v),v))
        if h==len(later):break
        before=current
        current=ingest(before,first if h==1 else fr)
        moves+=current.counts[ids]-before.counts[ids]
        last=n0+len(out['children'])
        child_hits+=int((current.counts[n0:last]-before.counts[n0:last]).sum())
        born+=len(current.counts)-len(before.counts)
        if h==2 and others is not None:
            current,written=additional(current,others,fr,first)
    return results,dict(written=written,matched=int(moves.sum()),child_hits=child_hits,births=born,
                     shift=float(np.linalg.norm(out['delta'][:3])*1000))


def contrast(reference,active):
    return torch.stack([effect(x,y) for x,y in zip(reference,active,strict=True)]).float()


def count(plan):
    return 2*int((plan>=0).sum())+int((plan>=BIRTH).sum())


def sample(s,i,seq):
    state,r=get(s,i,'fit')
    assert s in TRAIN and r['meta']['role']=='fit' and len(r['later'])==8
    p=cached(s,i,r)
    later=[seq[k] for k in r['later']]
    plan,par,score=decide(p,None)
    # Deliberate action exploration changes the deployed proposal, never its evidence after execution.
    rng=np.random.default_rng([9201,TRAIN.index(s),i])
    if rng.random()<.5:
        noise=torch.tensor(rng.gumbel(0,.16,(G,K)),dtype=torch.float32)
        plan=select(score+noise,p.inputs['legal'])
    trial,observed=evaluate_first(state,p,plan,par,*later[:2])
    keep,merit=review(p,None,plan,observed)
    return intervene(state,p,r,later,plan,par,score,trial,observed,keep,merit,rng)


def intervene(state,p,r,later,plan,par,score,trial,observed,keep,merit,rng):
    visible=exposed(plan,observed)
    assert count(plan)==64 and count(keep)==48
    assert (visible[:,:,0].sum(1)<=1).all() and int(visible[:,:,0].sum())==28
    views=support(state,p.x,later)
    follow=request(state,p.x,later[1])
    bank={}
    def branch(choice):
        key=choice.numpy().tobytes()
        if key not in bank:bank[key]=rollout(state,p,choice,par,later,views,follow)
        return bank[key]
    jobs=[]
    used=set()
    for split in (False,True):
        lo,hi=(BIRTH,K) if split else (0,BIRTH)
        same=(plan>=lo)&(plan<hi)
        kept=torch.where(same&(keep>=0))[0]
        undone=torch.where(same&(keep<0))[0]
        spare=torch.where((plan<0)&p.inputs['legal'][:,lo:hi].any(1))[0].numpy()
        for active in (True,False):
            j=int(rng.choice((kept if active else undone).numpy()))
            a=int(plan[j])
            base=keep.clone()
            if active:base[j]=-1
            else:base[kept[merit[kept].argmin()]]=-1
            old=base.clone()
            old[j]=a
            alt=base.clone()
            choices=[v for v in range(lo,hi) if p.inputs['legal'][j,v] and v!=a]
            alt[j]=int(rng.choice(choices))
            swap=base.clone()
            fresh=[int(k) for k in spare if int(k) not in used]
            t=int(rng.choice(fresh))
            used.add(t)
            swap[t]=lo+int(score[t,lo:hi].masked_fill(~p.inputs['legal'][t,lo:hi],-torch.inf).argmax())
            assert count(base)==48-(3 if split else 2)
            assert count(alt)==count(old)==count(swap)==48
            no,stats=branch(base)
            tests=[]
            for v,group in [(old,j),(alt,j),(swap,t)]:
                yes,after=branch(v)
                tests.append((group,int(v[group]),contrast(no,yes),after))
            jobs.append((active,split,stats,tests))
    return dict(meta=r['meta'],f=p.inputs,plan=plan,keep=keep,visible=visible,jobs=jobs,
               paths=len(bank),future=r['later'],offer=len(follow),pose=trial['pose'])


@torch.no_grad()
def run(s,slot):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert s in TRAIN
    stamp,seq=sequence(s)
    q=read(DATA/f'output/prefix_{s}.csv')
    goals=[int(v['index']) for v in q if v['role']=='fit' and v['track']==stamp]
    assert len(goals)==96
    d=DATA/'labels'/s
    d.mkdir(exist_ok=True,parents=True)
    for i in goals[slot::6]:
        where=d/f'{i}.pt'
        if where.exists():continue
        result=sample(s,i,seq)
        atomic(result,where)
        print(s,i,result['paths'],flush=True)


def collect():
    rows=[]
    for s in TRAIN:
        for v in read(DATA/f'output/prefix_{s}.csv'):
            if v['role']!='fit':continue
            i=int(v['index'])
            obj=torch.load(DATA/f'labels/{s}/{i}.pt',weights_only=True,map_location='cpu')
            assert obj['meta']['state']==v['state'] and len(obj['future'])==8 and min(obj['future'])>i
            assert count(obj['plan'])==64 and count(obj['keep'])==48
            assert (obj['visible'][:,:,0].sum(1)<=1).all() and len(obj['jobs'])==4
            for active,split,stat,tests in obj['jobs']:
                for typ,(j,a,raw,q) in zip(('chosen','same','exchange'),tests,strict=True):
                    assert bool(obj['visible'][j,a,0])==(typ=='chosen')
                    assert obj['f']['legal'][j,a] and (a>=BIRTH)==split
                    assert raw.shape==(2,7) and torch.isfinite(raw).all()
                    for h,x in zip((4,8),raw,strict=True):
                        rows.append(dict(scene=s,index=i,initially_kept=int(active),structural=int(split),variant=typ,
                              group=j,action=a,h=h,valid=int(x[6]),correct=int(x[0]),harm=int(x[1]),
                              gain_m=float(x[2]-x[3]),color=float(x[4]-x[5]),follow=q['written'],
                              base_follow=stat['written'],delta_births=q['births']-stat['births'],
                              changed_matches=q['matched']-stat['matched'],child_hits=q['child_hits'],
                              delta_motion_mm=q['shift']-stat['shift']))
    assert len(rows)==6912
    publish(PUB,'forks',rows)
    print('targets',len(rows),'different later births',sum(r['delta_births']!=0 for r in rows),
          'different aggregate matches',sum(r['changed_matches']!=0 for r in rows),
          'empty',sum(not r['valid'] for r in rows))


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(*[sys.argv[1][:-2],int(sys.argv[1][-1])])
