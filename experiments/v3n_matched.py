"""Lock one measured history for all policies. Score only *after* the delayed rollback."""
from pathlib import Path
import sys,os
import cv2
import torch
import numpy as np
from experiments.v3n_stream import (TRAIN,SEEDS,SCENES,Origins,Ledger,SeedMap,sensor_stream,record,
                                    context,ingest,intervene,select,review,accept,read)
from experiments.v3m_labels import panel,trajectory,effect
from experiments.v3n_train import load
from experiments.v3h_stream_report import publish


@torch.no_grad()
def run(s):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    order=[(i,v) for i,v in sensor_stream(Path('data'),s,Path('tracks')/(s+'.csv'),train=s in TRAIN) if v is not None]
    exclude={int(r['index']) for r in read(Path('cache')/s/'checked.csv')} if s in TRAIN else set()
    eligible=[p for p in range(1,len(order)-8) if order[p][0] not in exclude]
    visits=[eligible[j] for j in np.linspace(0,len(eligible)-1,8,dtype=int)]
    assert len(set(visits))==8
    methods=[('analytic',0,None)]+[(a,k,load(a,k,'cpu')) for a in ('joint','mlp','additive') for k in SEEDS]
    ledger,book=Ledger(),Origins()
    state=SeedMap(max_additions=3072)
    output=[]
    for pos,(i,fr) in enumerate(order):
        before=state
        state=ingest(before,fr)
        record(ledger,before,state)
        book.record(before,state,i)
        if pos not in visits:continue
        x,src,geo,f,props,prior=context(ledger,book,before,state,fr,order[pos-1][1])
        # Same 204 UIDs and same legal action table. No branch may mutate the source ledger.
        plans=[select(f['score'] if net is None else net(f)[0],f['valid']) for _,_,net in methods]
        future=[v for _,v in order[pos+1:pos+9]]
        normal=ingest(state,future[0])
        retained=[]
        for plan in plans:
            live=intervene(state,x,props,plan,prior)
            e=review(state,live,x['ids'],future[0])+review(normal,ingest(live,future[0]),x['ids'],future[1])
            keep,stats=accept('joint',plan,e.reshape(102,2,2).sum(1))
            assert (plan>=0).sum()==32 and (keep>=0).sum()==24
            retained.append(keep)
        # H=4,8 are not available at either decision. Rebuild the intervening associations.
        grids={h:(u,v) for h,_,u,v in panel(state,x,future,(4,8))}
        control=trajectory(state,future,grids)
        for (arm,k,_),kept in zip(methods,retained,strict=True):
            branch=intervene(state,x,props,kept,prior)
            later=trajectory(branch,future,grids)
            for h,a,b in zip((4,8),control,later,strict=True):
                fx=effect(a,b).numpy()
                output.append(dict(scene=s,arm=arm,seed=k,prefix=visits.index(pos),h=h,writes=64,retained=48,
                  correct=int(fx[0]),harm=int(fx[1]),gain_m=fx[2],loss_m=fx[3],
                  photo_gain=fx[4],photo_loss=fx[5],valid=int(fx[6])))
        print(s,pos,len(output),flush=True)
    assert len(output)==160
    publish(Path('output'),'matched_'+s,output)


def collect():
    base=Path(os.environ['DATA'])/'output'
    values=[]
    for s in SCENES:
        rows=read(base/f'matched_{s}.csv')
        masks={}
        for r in rows:
            t=(r['prefix'],r['h'])
            assert masks.setdefault(t,r['valid'])==r['valid'] and r['writes']=='64' and r['retained']=='48'
        for arm in ['analytic','joint','mlp','additive']:
            for h in [4,8]:
                selected=[r for r in rows if r['arm']==arm and int(r['h'])==h]
                assert len(selected)==(8 if arm=='analytic' else 24)
                def total(k):return sum(float(r[k]) for r in selected)
                count=total('valid')
                values.append(dict(scene=s,arm=arm,h=h,windows=len(selected),valid=int(count),
                    fixed_pp=100*total('correct')/count,harm_pp=100*total('harm')/count,
                    net_pp=100*(total('correct')-total('harm'))/count,
                    capped_gain_cm=100*(total('gain_m')-total('loss_m'))/count,
                    photo=(total('photo_gain')-total('photo_loss'))/count))
    publish(Path('results/v3n'),'matched',values)
    for h in [4,8]:
        for arm in ['analytic','joint','mlp','additive']:
            group=[r for r in values if r['scene'] not in TRAIN and r['arm']==arm and r['h']==h]
            print(h,arm,*[np.mean([r[q] for r in group]) for q in ('fixed_pp','harm_pp','net_pp','capped_gain_cm')])


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(sys.argv[1])
