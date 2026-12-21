"""Fixed-site interventions. The four futures never become features of the policy."""
import os,sys
from dataclasses import replace
from pathlib import Path
import cv2,numpy as np,torch
from scipy.spatial import cKDTree
from experiments.v3q_protocol import DATA,PUB,VP,sequence,read,publish,TRAIN,SCENES
from experiments.v3p_protocol import get,atomic
from experiments.v3p_forks import support,rollout,request
from experiments.v3p_act import cached,apply,decide,evaluate_first,review,exposed
from experiments.v3m_labels import measure
from splatgain.v3p_solve import realize,proposal,initial
from splatgain.v3p_rays import G,K,BIRTH,camera,trace
from splatgain.v3_learn_data import packed,visibility,project
from splatgain.v3_learn import raster


def render(q,fr,xy,v):
    # Pixel and neighbour queries remain fixed in the image; world rows are projected again.
    uv,z=project(q,fr)
    h,w=fr.size
    live=np.flatnonzero((z>.05)&(uv[:,0]>-8)&(uv[:,0]<w+8)&(uv[:,1]>-8)&(uv[:,1]<h+8))
    n=min(16,len(live))
    if not n:return torch.zeros(len(xy),4,5),torch.full((len(xy),4),-1)
    ids=live[cKDTree(uv[live]).query(xy,k=list(range(1,n+1)))[1]]
    ids=np.take_along_axis(ids,np.lexsort((ids,z[ids]),axis=1),axis=1)
    lens=dict(v,T=torch.as_tensor(fr.pose,dtype=torch.float32),uv=v['uv'].repeat_interleave(n,0))
    a=raster(q[ids.ravel()],lens).view(len(xy),n,4,5)
    trans=torch.cumprod(1.-a[:,:-1,:,4:],1)
    top=torch.cat([a[:,:1],a[:,1:]*trans],1)
    im=top.sum(1)
    which=torch.from_numpy(ids).gather(1,top[...,4].argmax(1))
    which[im[...,4]<.50]=-1
    return im,which


def measured(p,state,anchor,mid):
    field=packed(state.field)
    result=[]
    for j,fr in enumerate((anchor,mid)):
        view=p.x['cur'] if not j else visibility(field,p.x['ids'].numpy(),fr)
        base=trace(field,p.x,p.values,view)[0][:,0]
        xy=project(field,fr)[0][p.x['ids'].numpy()]
        ref,who=render(field,fr,xy,view)
        truth=view['obs'][...,3]
        a=base[...,4]
        depth=base[...,3]/a.clamp_min(1.e-5)
        uv=view['uv']
        ray=(uv-view['lens'][2:])/view['lens'][:2]
        along=(torch.cat([ray,torch.ones_like(a[...,None])],-1)*view['normal'][:,None]).sum(2)
        mask=view['inside'].bool()&(truth>=.3)&(truth<=8.)&p.inputs['legal'].any(1).repeat_interleave(2)[:,None]
        keys=(uv[...,1]*160+uv[...,0]).long()
        _,idx=np.unique(keys[mask].numpy(),return_index=True)
        unique=torch.zeros_like(mask).flatten()
        unique[torch.where(mask.flatten())[0][idx]]=True
        unique=unique.view_as(mask)
        r=(truth-depth)*along
        weight=unique.float()*(a>=.45)*(r.abs()<.15)*(along.abs()>.2)/(.028**2+r.square())
        result.append((fr,xy,view,r,along,weight*(1. if j else .65),who,unique,ref))
    return result


def cost(q,v):
    depth,good,photo,ok=measure(q,v)
    return ((~good).float()+4*depth+.5*photo)*ok


def compare(p,q,edit,plan,meas):
    # Same linearization, same robust weights, same measured rays for both evaluations.
    i=torch.arange(G)
    valid=plan>=0
    vec=torch.zeros(G,10)
    vec[:,:6]=edit['pose']
    vec[valid,6]=edit['shift']/.006
    vec[plan>=BIRTH,7]=edit['growth']/.009
    vec[valid,8]=-1
    vec[~valid,9]=-1
    M=p.inputs['moment'][i,plan.clamp_min(0)]
    linear=.5*(M[:,9,9]-(vec*(M@vec[:,:,None])[:,:,0]).sum(1)).sum()
    real=flip=hit=visible=0
    for j,(fr,xy,v,r,a,w,owner,unique,ref) in enumerate(meas):
        T=camera(fr,edit['delta']) if j else fr
        im,who=render(q,T,xy,v)
        z=im[...,3]/im[...,4].clamp_min(1.e-5)
        actual=torch.where(im[...,4]>.2,((v['obs'][...,3]-z)*a).clamp(-.20,.20),r)
        real+=.5*float(((r.square()-actual.square())*w).sum())
        flip+=int(((who!=owner)&unique).sum())
        visible+=int(unique.sum())
        hit+=int((measure(im,v)[1]&unique).sum())-int((measure(ref,v)[1]&unique).sum())
    assert abs(sum(float((r.square()*w).sum()) for _,_,_,r,_,w,_,_,_ in meas)-float(M[:,9,9].sum()))<.003
    return dict(linear=float(linear),rendered=real,flip=flip,valid=visible,changed_ok=hit)


def branch_score(measured):
    return torch.stack([sum(((~good).float()+4*depth+.5*photo)*mask for depth,good,photo,mask in [row])
                        .reshape(G,8).sum(1) for row in measured],0)


def make(s,i,role,seq):
    state,r=get(s,i,role)
    p=cached(s,i,r)
    later=[seq[k] for k in r['later']]
    if role=='fit':
        old=torch.load(VP/f'run/labels/{s}/{i}.pt',map_location='cpu',weights_only=True)
        assert old['meta']['state']==r['meta']['state'] and old['future']==r['later']
        plan,keep=old['plan'],old['keep']
        z=torch.zeros(G,9)
        offer,w=evaluate_first(state,p,plan,z,*later[:2])
        assert torch.equal(exposed(plan,w),old['visible'])
        predicted,_=review(p,None,plan,w)
        assert torch.equal(predicted,keep)
        score=proposal(p.inputs,z,initial(p.inputs))[0]
    else:
        plan,z,score=decide(p,None)
        offer,w=evaluate_first(state,p,plan,z,*later[:2])
        keep,_=review(p,None,plan,w)
    assert int((keep>=4).sum())==6 and int((keep>=0).sum())==21
    oldplan=keep.clone()
    free=score[:,:4].masked_fill(~p.inputs['legal'][:,:4],-torch.inf).argmax(1)
    oldplan[keep>=4]=free[keep>=4]
    assert torch.equal(keep>=0,oldplan>=0)
    test=measured(p,state,seq[i],later[0])
    views=support(state,p.x,later)
    other=request(state,p.x,later[1])
    trials=[]
    empty=torch.full_like(keep,-1)
    for name,decision,frozen in [('none',empty,True),('old',oldplan,True),('pose',oldplan,False),
                                 ('child',keep,True),('both',keep,False)]:
        edit=realize(p,decision,z,frozen)
        current=apply(state,p.x,edit)
        metrics=compare(p,packed(current.field),edit,decision,test)
        late,track=rollout(state,p,decision,z,later,views,other,frozen=frozen)
        shifts=edit['delta']
        metrics.update(mode=name,mm=float(np.linalg.norm(shifts[:3])*1000),angle=float(np.degrees(np.linalg.norm(shifts[3:]))),
                       writes=int(edit['use'].sum())+len(edit['children']),born=len(edit['children']),
                       follow=track['written'],child_hits=track['child_hits'],births=track['births'],matched=track['matched'])
        success=torch.stack([((g&v).reshape(G,8)).sum(1) for _,g,_,v in late])
        count=torch.stack([v.reshape(G,8).sum(1) for _,g,_,v in late])
        trials.append((metrics,branch_score(late),success,count))
    assert all(torch.equal(t[3],trials[0][3]) for t in trials)
    return dict(meta=r['meta'],trials=trials,keep=keep,old=oldplan,plan=plan)


@torch.no_grad()
def run(s,part,n):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    stamp,seq=sequence(s)
    rows=read(DATA/f'output/prefix_{s}.csv')
    d=DATA/f'labels/{s}'
    d.mkdir(exist_ok=True)
    for q in rows[part::n]:
        assert q['sensor']==stamp
        i=int(q['index'])
        path=d/f'{i}.pt'
        if path.exists():continue
        assert q['role']=='diagnostic' or s in TRAIN
        obs=make(s,i,q['role'],seq)
        atomic(obs,path)
        print(s,i,obs['trials'][-1][0]['rendered'],flush=True)


def collect():
    rows=[];differences=[]
    for rec in read(PUB/'prefixes.csv'):
        s,i,role=rec['scene'],int(rec['index']),rec['role']
        sample=torch.load(DATA/f'labels/{s}/{i}.pt',map_location='cpu',weights_only=True)
        assert sample['meta']['state']==rec['state']
        records=[]
        for t,loss,hits,count in sample['trials']:
            r=dict(scene=s,index=i,role=role,**t,valid4=int(count[0].sum()),valid8=int(count[1].sum()),
                ok4=int(hits[0].sum()),ok8=int(hits[1].sum()),loss4=float(loss[0].sum()),loss8=float(loss[1].sum()))
            records.append(r)
        rows.extend(records)
        zero,old,pose,birth,joint=records
        def gain(key):return joint[key]-pose[key]-birth[key]+old[key]
        differences.append(dict(scene=s,index=i,role=role,
            predicted=joint['linear']-zero['linear'],realized=joint['rendered']-zero['rendered'],
            interaction_pred=gain('linear'),interaction_real=gain('rendered'),ok_interaction_4=gain('ok4'),
            ok_interaction_8=gain('ok8'),late_loss_interaction=-gain('loss8'),
            held=joint['valid8'],mm=joint['mm'],flip=joint['flip'],child_hits=joint['child_hits']))
    assert len(rows)==1720
    publish(PUB,'counterfactual',rows)
    publish(PUB,'interaction',differences)
    for k in ['fit','diagnostic']:
        q=[v for v in differences if v['role']==k]
        print(k,len(q),'positive forecast / negative measured',sum(r['predicted']>0 and r['realized']<0 for r in q),
           'cap',sum(r['mm']>2.9999 for r in q),'flip interaction',sum(r['interaction_pred']*r['interaction_real']<0 for r in q))


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(sys.argv[1][:-2],int(sys.argv[1][-1]),int(sys.argv[2]))
