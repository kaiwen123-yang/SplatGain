"""Mechanism-only bidirectional perturbations. Do not select a production trajectory here."""
import numpy as np,torch,cv2,sys,os
from experiments.v3q_protocol import DATA,SCENES,sequence,PUB,VP,read,publish
from experiments.v3q_forks import measured,render,apply,realize,cached,get,packed,camera
from splatgain.v3p_rays import G
from splatgain.v3q_policy import held,fit
from experiments.v3m_labels import measure

STEPS=(-1.,-.5,-.25,-.125,0.,.125,.25,.5,1.)


def energy(field,support,delta):
    fr,xy,v,r,along,w,owner,unique,ref=support
    im,who=render(field,camera(fr,delta),xy,v)
    z=im[...,3]/im[...,4].clamp_min(1.e-5)
    err=torch.where(im[...,4]>.2,((v['obs'][...,3]-z)*along).clamp(-.2,.2),r)
    return .5*err.square()*w,who,measure(im,v)[1],im[...,4]>=.5


@torch.inference_mode()
def run(s):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    stamp,seq=sequence(s)
    rows=[]
    for r in read(DATA/f'output/prefix_{s}.csv'):
        if r['role']!='diagnostic':continue
        i=int(r['index'])
        state,m=get(s,i,'diagnostic')
        assert stamp==r['sensor']
        p=cached(s,i,m)
        A=torch.load(DATA/f'labels/{s}/{i}.pt',weights_only=True,map_location='cpu')
        mid=seq[m['later'][0]]
        meas=measured(p,state,seq[i],mid)[1]
        support=meas[5]>0
        check=held(packed(state.field),p,mid)
        par=torch.zeros(G,9)
        for name,plan in [('old',A['old']),('child',A['keep'])]:
            predicted=realize(p,plan,par)
            guarded=fit(p,'direct',plan,par,check)
            neutral=realize(p,plan,par,True)
            q=packed(apply(state,p.x,neutral).field)
            b,z,ok,hits=energy(q,meas,neutral['delta'])
            for step in STEPS:
                # Hold all Gaussian parameters at the zero-camera solution.
                v,a,right,new=energy(q,meas,step*predicted['delta'])
                gain=b-v
                switched=(a!=z)&support
                same=(~switched)&support
                # Separately condition local variables on that very same pose.
                opt=realize(p,plan,par,force_pose=step*predicted['pose'])
                other=packed(apply(state,p.x,opt).field)
                rerun=energy(other,meas,opt['delta'])[0]
                rows.append(dict(scene=s,index=i,variant=name,step=step,accepted=guarded['fraction'],
                    cap=int(np.linalg.norm(predicted['delta'][:3])>.0029999),
                    motion_mm=float(1000*np.linalg.norm(predicted['delta'][:3])),
                    support=int(support.sum()),changed_owner=int(switched.sum()),gain_same=float(gain[same].sum()),
                    gain_switched=float(gain[switched].sum()),gain=float(gain.sum()),gain_reoptimized=float((b-rerun).sum()),
                    success_delta=int((right&support).sum())-int((ok&support).sum()),
                    lost_hit=int((hits&~new&support).sum()),new_hit=int((~hits&new&support).sum())))
                if step==0:assert abs(rows[-1]['gain'])<1.e-6 and abs(rows[-1]['gain_reoptimized'])<1.e-6
        print(s,i,len(rows),flush=True)
    publish(DATA/'output','direction_'+s,rows)


def collect():
    rows=sum([read(DATA/f'output/direction_{s}.csv') for s in SCENES],[])
    assert len(rows)==1008
    for r in rows:assert abs(float(r['gain_same'])+float(r['gain_switched'])-float(r['gain']))<.001
    publish(PUB,'direction',rows)
    for dev in [True,False]:
        for a in ('old','child'):
            for step in STEPS:
                q=[r for r in rows if r['scene'].startswith('1_')==dev and a==r['variant'] and float(r['step'])==step]
                def total(k):return sum(float(r[k]) for r in q)
                print(dev,a,step,len(q),sum(float(r['gain'])>1.e-5 for r in q),
                      *[round(total(k),4) for k in ['gain','gain_same','gain_switched','support','changed_owner','success_delta']])


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(sys.argv[1])
