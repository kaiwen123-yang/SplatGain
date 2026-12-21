"""Post-fit, same-prefix transfer and branch tests. Query frames never drive decisions."""
import os,sys
from pathlib import Path
import cv2,numpy as np,torch
from experiments.v3p_protocol import DATA,SCENES,PUB,sequence,get,read,publish,TRAIN
from experiments.v3p_stream import policy,settle,model,SEEDS,key,FREEZE,CROSS
from experiments.v3p_act import cached,apply,observe
from experiments.v3p_forks import support,rollout,contrast,request,count
from splatgain.v3p_solve import realize
from splatgain.v3p_rays import camera

JOBS=[('direct',0),('directfix',0),('directold',0)]
JOBS+=[(a,k) for k in SEEDS for a in ('coupled','mlp','static','blind','freeze','mlpfix','old','mlpold','shared','sharedmlp')]


@torch.inference_mode()
def test(s,nets):
    stamp,seq=sequence(s)
    targets=[r for r in read(DATA/f'output/prefix_{s}.csv') if r['role']=='diagnostic']
    assert len(targets)==8 and all(r['track']==stamp for r in targets)
    rows=[]
    for index,r in enumerate(targets):
        i=int(r['index'])
        state,raw=get(s,i,'diagnostic')
        p=cached(s,i,raw)
        later=[seq[j] for j in raw['later']]
        views=support(state,p.x,later)
        other=request(state,p.x,later[1])
        zero=torch.zeros(102,9)
        empty=torch.full((102,),-1,dtype=torch.long)
        ref,base=rollout(state,p,empty,zero,later,views,other,True)
        donor=None
        def process(arm,k,retained,par,force,selected):
            result,stats=rollout(state,p,retained,par,later,views,other,force=force)
            for h,fx in zip([4,8],contrast(ref,result),strict=True):
                rows.append(dict(scene=s,index=i,arm=arm,seed=k,h=h,initial=count(selected),retained=count(retained),
                     new=int((retained>=4).sum()),valid=int(fx[-1]),correct=int(fx[0]),harm=int(fx[1]),
                     gain_m=float(fx[2]-fx[3]),color=float(fx[4]-fx[5]),motion=stats['shift'],
                     follow=stats['written'],reference_follow=base['written'],child_hits=stats['child_hits'],
                     delta_births=stats['births']-base['births'],delta_matches=stats['matched']-base['matched']))
        for a,k in JOBS:
            net=nets.get((key(a),k))
            plan,par=policy(p,net,a)
            x,y=donor if a in CROSS else (None,None)
            stage=realize(p,plan,par,a in FREEZE,x)
            trial=apply(state,p.x,stage)
            obs=observe(state,trial,p.x,camera(later[0],stage['delta']),later[1])
            kept,_=settle(p,net,a,plan,obs)
            expected=realize(p,kept,par,a in FREEZE,y)
            assert count(plan)==64 and count(kept)==48
            process(a,k,kept,par,expected['pose'],plan)
            if a=='direct':
                donor=stage['pose'],expected['pose']
                process('motion',0,empty,zero,donor[1],empty)
            if a=='coupled':
                # Same committed UID set but either lock the camera, or use fixed physical damping.
                process('locked',k,kept,par,torch.zeros(6),plan)
                process('unit',k,kept,zero,None,plan)
        print(s,index+1,len(rows),flush=True)
    assert len(rows)==8*(len(JOBS)+7)*2
    publish(DATA/'output','matched_'+s,rows)


def collect():
    table=[]
    for s in SCENES:
        r=read(DATA/f'output/matched_{s}.csv')
        assert len(r)==640
        for k in set(t['index'] for t in r):
            for h in ['4','8']:
                rows=[v for v in r if v['index']==k and v['h']==h]
                assert len(rows)==40 and len({v['valid'] for v in rows})==1
                assert all((v['initial'],v['retained'])==('64','48') for v in rows if v['arm']!='motion')
                assert len({v['motion'] for v in rows if v['arm'] in ['direct','motion',*CROSS]})==1
        for arm in sorted(set(v['arm'] for v in r)):
            for h in ['4','8']:
                q=[v for v in r if v['arm']==arm and v['h']==h]
                def total(key):return sum(float(v[key]) for v in q)
                n=total('valid')
                table.append(dict(scene=s,arm=arm,h=h,windows=len(q),valid=int(n),empty=sum(int(v['valid'])==0 for v in q),
                    correction_pp=100*total('correct')/n,harm_pp=100*total('harm')/n,
                    net_pp=100*(total('correct')-total('harm'))/n,gain_cm=100*total('gain_m')/n,
                    child_hits=total('child_hits')/len(q),follow=total('follow')/len(q),
                    reference_follow=total('reference_follow')/len(q),new=total('new')/len(q)))
    publish(PUB,'matched',table)
    for a in sorted({r['arm'] for r in table}):
        print(a,*[round(float(np.mean([r[k] for r in table if r['scene'] not in TRAIN and r['arm']==a and r['h']==h])),6)
                  for h in ('4','8') for k in ('net_pp','harm_pp','gain_cm')])


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=='collect':collect()
    else:
        torch.cuda.set_per_process_memory_fraction(.046)
        nets={(a,k):model(a,k)[0] for a in ('coupled','mlp','static') for k in SEEDS}
        for s in sys.argv[1:]:test(s,nets)
