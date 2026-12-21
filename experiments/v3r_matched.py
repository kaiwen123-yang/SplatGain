"""Identify path dependence at 56 equal histories. h=4/8 never enters the writer."""
from pathlib import Path
import cv2,torch,os,sys
import numpy as np
from experiments.v3r_prefix import DATA,SCENES,PUB,TRAIN,sequence,read,publish
from experiments.v3r_stream import model,stats
from experiments.v3p_protocol import get
from experiments.v3p_act import cached,apply,observe
from experiments.v3p_forks import support,rollout,replay,request,contrast
from splatgain.v3p_rays import camera,G
from splatgain.v3_learn_data import packed,visibility
from splatgain.v3r_policy import (choose,compare,panel,accepted,fit,charge,providers,
                                   JOBS,SEEDS,MAIN,ARMS,CROSS)
from splatgain.v3p_solve import realize

Q=[('direct',0)]+[(a,k) for a in ['joint','mlp'] for k in SEEDS]
# First 50 cases re-execute the actual proposal and review. Additional interventions
# change only the stated decision at the same TTT locations and evidence.
EXTRA=['ttt_locked','ttt_uncut','ttt_keepD','ttt_keepM','ttt_no_second','ttt_swapD','ttt_swapM']
CASES=JOBS+Q+[(a,k) for a in EXTRA for k in SEEDS]


@torch.inference_mode()
def run(s,nets):
    stamp,seq=sequence(s)
    windows=read(DATA/f'output/prefix_{s}.csv')
    rows=[]
    for r in windows:
        i=int(r['index'])
        state,raw=get(s,i,'diagnostic')
        p=cached(s,i,raw)
        assert raw['meta']['track']==stamp and r['role']=='diagnostic'
        later=[seq[t] for t in raw['later']]
        field=packed(state.field)
        witness=visibility(field,p.x['ids'].numpy(),later[0])
        guard=panel(field,p,later[0],witness)
        views=support(state,p.x,later)
        other=request(state,p.x,later[1])
        empty=torch.full((G,),-1,dtype=torch.long)
        ref,z=rollout(state,p,empty,torch.zeros(G,9),later,views,other,True)
        results={}
        def evaluate(label,k,plan,keep,out):
            assert charge(plan)==64 and charge(keep)==48
            assert torch.equal(plan[keep>=0],keep[keep>=0])
            outcome,ledger=replay(state,p,out,later,views,other)
            for h,fx in zip((4,8),contrast(ref,outcome),strict=True):
                rows.append(dict(scene=s,index=i,arm=label,seed=k,h=h,writes=64,retained=48,
                     children=int((keep>=4).sum()),valid=int(fx[6]),correct=int(fx[0]),damage=int(fx[1]),
                     gain_m=float(fx[2]-fx[3]),color=float(fx[4]-fx[5]),mm=ledger['shift'],matched=ledger['matched'],
                     secondary=ledger['written'],secondary_ref=z['written'],later_births=ledger['births']-z['births'],
                     child_hits=ledger['child_hits'],switch=out.get('audit',{}).get('switch',0),
                     refined=out.get('audit',{}).get('refined',0)))
            results[label,k]=(plan,keep)
        for k in SEEDS:
            models=nets[k]
            offers={t:compare(p,t,m) for t,m in models.items()}
            for a,j in JOBS+Q:
                if j!=k and not (j==0 and k==SEEDS[0]):continue
                net=models[providers(a)[0]]
                plan,par=choose(p,a,offers)
                stage=fit(p,a,plan,par,guard)
                live=apply(state,p.x,stage)
                obs=observe(state,live,p.x,camera(later[0],stage['delta']),later[1])
                keep=accepted(p,a,net,plan,obs)
                out=fit(p,a,keep,par,guard)
                stats(a,plan,keep,stage,out,obs,False)
                evaluate(a,j,plan,keep,out)
                if a!='ttt':continue
                for label in EXTRA:
                    x,y=plan,keep
                    if label.endswith('locked'):trial=realize(p,y,par,True)
                    elif label.endswith('uncut'):trial=realize(p,y,par)
                    elif label.endswith('no_second'):trial=fit(p,'joint',y,par,guard)
                    elif 'keep' in label:
                        y=accepted(p,a,models[label[-1].lower()],x,obs)
                        trial=fit(p,a,y,par,guard)
                    else:
                        # Idealized fixed retained set. Do not reinterpret this as a new online review.
                        x,_=choose(p,'t'+label[-1].lower()+'t',offers)
                        assert torch.equal(plan>=0,x>=0) and torch.equal(plan>=4,x>=4)
                        y=torch.where(keep>=0,x,keep)
                        trial=fit(p,a,y,par,guard)
                    evaluate(label,k,x,y,trial)
        assert set(results)==set(CASES)
        print(s,i,len(rows),flush=True)
    assert len(rows)==8*len(CASES)*2
    publish(DATA/'output','matched_'+s,rows)


def collect():
    summary=[]
    allrows=[]
    for s in SCENES:
        rows=read(DATA/f'output/matched_{s}.csv')
        assert len(rows)==8*len(CASES)*2==len({(r['index'],r['arm'],r['seed'],r['h']) for r in rows})
        allrows+=rows
        for i in set(r['index'] for r in rows):
            for h in ('4','8'):
                block=[v for v in rows if v['index']==i and v['h']==h]
                assert len(block)==len(CASES) and len({v['valid'] for v in block})==1
                assert all((v['writes'],v['retained'])==('64','48') for v in block)
        for a,k in CASES:
            for h in ('4','8'):
                z=[v for v in rows if v['arm']==a and v['h']==h and int(v['seed'])==k]
                def total(t):return sum(float(v[t]) for v in z)
                n=total('valid')
                assert n>0 and len(z)==8
                summary.append(dict(scene=s,arm=a,seed=k,h=h,windows=len(z),valid=int(n),empty=sum(v['valid']=='0' for v in z),
                    corrected=100*total('correct')/n,damaged=100*total('damage')/n,net_pp=100*(total('correct')-total('damage'))/n,
                    gain_cm=100*total('gain_m')/n,**{t:total(t)/len(z) for t in
                    ['writes','retained','children','mm','matched','secondary','secondary_ref','child_hits','switch','refined']}))
    publish(PUB,'matched',summary)
    publish(PUB,'horizons',allrows)
    for a in MAIN+EXTRA:
        print(a,*[round(float(np.mean([r[t] for r in summary if r['scene'] not in TRAIN and r['arm']==a and r['h']==h])),6)
                  for h in ('4','8') for t in ('net_pp','damaged','gain_cm')])


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='collect':collect()
    else:
        torch.cuda.set_per_process_memory_fraction(.045)
        nets={k:{a:model(a,k)[0] for a in ARMS} for k in SEEDS}
        for s in sys.argv[1:]:
            if not (DATA/f'output/matched_{s}.csv').exists():run(s,nets)
