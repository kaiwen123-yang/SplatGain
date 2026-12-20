"""After fitting, audit signed effect discrimination on fresh matched, single-action probes."""
import os,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import cv2
import torch
from experiments.v3m_stream import model,record,ingest,SCENES,SEEDS
from experiments.v3m_labels import trajectory,apply,effect,losses,panel
from experiments.v3i_learn_stream import Ledger
from experiments.v3h_stream_report import read,publish
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import TRAIN,sensor_stream,packet
from splatgain.v3m_learn import ARMS
from splatgain.v3l_learn import packet as features

METHODS=('dual','mlp','v3l','direct')


def auc(positive,rank):
    p=int(positive.sum())
    n=len(rank)-p
    if not p or not n:return ''
    return float((rankdata(rank)[positive].sum()-p*(p+1)/2)/(p*n))


@torch.no_grad()
def run(scene):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if scene not in SCENES:raise ValueError(scene)
    frames=[(i,f) for i,f in sensor_stream(Path('data'),scene,Path('tracks')/(scene+'.csv'),
                                         train=scene in TRAIN) if f is not None]
    avoid=set()
    if scene in TRAIN:
        avoid={int(q['index']) for q in read(Path('cache')/scene/'checked.csv')}
    pool=[j for j in range(1,len(frames)-8) if frames[j][0] not in avoid]
    selected=[pool[t] for t in np.linspace(0,len(pool)-1,num=12,dtype=int)]
    assert len(set(selected))==12
    ensemble={a:[model(a,k)[0] for k in SEEDS] for a in METHODS[:-1]}
    ledger=Ledger()
    state=SeedMap(max_additions=3072)
    samples=[]
    for pos,(i,fr) in enumerate(frames):
        prev=state
        state=ingest(prev,fr)
        record(ledger,prev,state)
        if pos not in selected:continue
        x=packet(prev,state,fr,frames[pos-1][1],sites=204)
        rev=ledger.revisions(state,np.arange(len(state.counts)),x)
        prior=ledger.store[x['ids'],:6]
        f,props=features(x,rev)
        feed={k:t.cuda() for k,t in f.items()}
        rank=f['direct'].masked_fill(~f['valid'],-torch.inf).amax(1).argsort(stable=True,descending=True).numpy()
        rng=np.random.default_rng(700000*SCENES.index(scene)+i+43)
        candidates=np.r_[rng.choice(rank[:64],4,replace=False),rng.choice(rank[64:],4,replace=False)]
        scores={}
        for a,nets in ensemble.items():
            out=[net(feed) for net in nets]
            val=torch.stack([p[1] for p in out]).mean(0)
            two=torch.stack([p[2] for p in out]).mean(0) if a!='v3l' else torch.stack([val,-val],2)
            scores[a]=torch.cat((val[:,:,None],two),2).cpu().numpy()
        value=f['direct']
        scores['direct']=torch.stack([value,value,-value],2).numpy()
        # No future data are read into feature extraction, model scores or candidate selection.
        future=[t[1] for t in frames[pos+1:pos+9]]
        views={h:(c,v) for h,_,c,v in panel(state,x,future)}
        base=trajectory(state,future,views)
        for site in candidates:
            for j in torch.where(f['valid'][site])[0].tolist():
                act=torch.full((204,),-1,dtype=torch.long)
                act[site]=j
                tmp=apply(state,x,props,act,prior)
                diff=torch.stack([effect(u,v) for u,v in zip(base,trajectory(tmp,future,views),strict=True)])
                positive,negative=losses(diff.mean(0)).tolist()
                row=dict(scene=scene,prefix=selected.index(pos),slot=int(site),action=j,
                         correction=int(diff[:,0].sum()),regression=int(diff[:,1].sum()),gain=positive,harm=negative)
                for a in METHODS:
                    for key,value in zip(['value','fix','damage'],scores[a][site,j],strict=True):
                        row[a+'_'+key]=float(value)
                samples.append(row)
        print(scene,pos,len(samples),flush=True)
    publish(Path('output'),'check_'+scene,samples)


def stats():
    root=Path(os.environ['DATA'])/'output'
    evidence={s:read(root/f'check_{s}.csv') for s in SCENES}
    rows=[]
    for name,items in list(evidence.items())+[(label,sum([evidence[s] for s in SCENES if (s in TRAIN)==train],[]))
                              for label,train in [('dev_pooled',False),('training_pooled',True)]]:
        def col(k):return np.array([float(x[k]) for x in items])
        net=col('gain')-col('harm')
        change=abs(net)>1e-5
        good=col('correction')>0
        bad=col('regression')>0
        for a in METHODS:
            sign=col(a+'_value')
            fields=dict(group=name,method=a,probes=len(items),nonzero=int(change.sum()),
                correction=int(good.sum()),damage=int(bad.sum()),both=int((bad&good).sum()),
                auc_net=auc(net[change]>0,sign[change]),auc_fix=auc(good,col(a+'_fix')),
                auc_damage=auc(bad,col(a+'_damage')),accepted=int((sign>0).sum()),
                harmful_accept=int(((net<-1e-5)&(sign>0)).sum()),
                missed_benefit=int(((net>1e-5)&(sign<=0)).sum()))
            rows.append(fields)
            if 'pooled' in name:print(name,a,fields['probes'],fields['nonzero'],fields['auc_net'],fields['auc_fix'],fields['auc_damage'])
    publish(Path('results/v3m'),'identify',rows)


if __name__=='__main__':
    if sys.argv[1]=='collect':stats()
    else:run(sys.argv[1])
