"""Verify counterfactual clocks, physical groups, available late labels and model parity."""
from pathlib import Path
import os,sys
import numpy as np
import torch
from experiments.v3o_train import load,ARMS,SEEDS,TRAIN,STEPS
from experiments.v3n_stream import SCENES
from experiments.v3m_labels import losses
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest

PUB=Path(__file__).resolve().parents[1]/'results/v3o'


def labels():
    rows=[]
    exposures=[]
    for s in TRAIN:
        book=read(Path('cache')/s/'checked.csv')
        assert len(book)==96 and len(list(Path('labels',s).glob('*.pt')))==96
        counts=np.zeros(5,'i8')
        branches={1:[],2:[],4:[],8:[]}
        for r in book:
            i=int(r['index'])
            e=torch.load(Path('labels',s,f'{i}.pt'),weights_only=True,map_location='cpu')
            assert e['track']==r['track_sha'] and e['scene']==s and e['index']==i
            assert e['clock']==sorted(set(e['clock'])) and min(e['clock'])>i
            assert e['h']==[h for h in (1,2,4,8) if h<=len(e['clock'])]
            f=e['features']
            assert len(e['ids'].unique())==204 and len(e['probes'])==6
            assert (f['weight'][e['plan']>=0].sum()==32)
            owner=f['owner']
            assert torch.equal(owner[::2],owner[1::2])
            used=e['sources'][owner[::2]>=0]
            assert (used[:,0]!=used[:,1]).all() and (used>=0).all()
            assert torch.equal(torch.bincount(owner[owner>=0],minlength=102),2*f['weight'])
            counts+=np.bincount(f['weight'].numpy(),minlength=5)
            for j,a,x,y,u,v in e['probes']:
                assert f['valid'][j,a] and e['plan'][j]>=0 and x.shape==y.shape
                assert torch.equal(x[:2],y[:2]) and torch.equal(x[:,6],y[:,6]) and 0<=u<=32 and 0<=v<=32
                for h,F,G in zip(e['h'],x,y,strict=True):
                    f1,f2=losses(F).tolist()
                    g1,g2=losses(G).tolist()
                    branches[h].append((f1-f2,g1-g2,F[0].item(),F[1].item(),u,v))
        for h,t in branches.items():
            a,b,c,d,u,v=np.array(t).T
            rows.append(dict(scene=s,h=h,tests=len(a),different=int((abs(a-b)>1e-5).sum()),
                 reversal=int((a*b<-1.e-8).sum()),correct=int(c.sum()),damage=int(d.sum()),
                 mean_abs=float(np.mean(abs(a-b))),extra_writes_control=u.sum() if h>2 else 0,
                 extra_writes_edited=v.sum() if h>2 else 0))
        exposures.append(dict(scene=s,windows=len(book),**{f'groups_{2*k}':counts[k] for k in (1,2,3,4)}))
    print('total',sum(q['tests'] for q in rows),'late',sum(q['tests'] for q in rows if q['h']>2),
          'different',sum(q['different'] for q in rows),'flipped',sum(q['reversal'] for q in rows))
    print(exposures)
    publish(PUB,'labels',rows)
    publish(PUB,'candidates',exposures)


def models():
    rows=[]
    for a in ARMS:
        for k in SEEDS:
            net=load(a,k,'cpu')
            p=Path(f'fit/{a}_{k}')
            log=read(p/'steps.csv')
            assert all(torch.isfinite(x).all() for x in net.parameters())
            assert len(log)==STEPS and len(set((v['scene'],v['sample']) for v in log))==288
            assert np.isfinite([[float(v[q]) for q in ['edit','review','norm']] for v in log]).all()
            rows.append(dict(arm=a,seed=k,steps=len(log),parameters=sum(t.numel() for t in net.parameters()),
                             model=digest(p/'model.pt'),trace=digest(p/'steps.csv')))
    assert len(set(r['parameters'] for r in rows))==1
    publish(PUB,'models',rows)
    print(len(rows),rows[0]['parameters'],sum(r['steps'] for r in rows))


def exchange():
    items=[]
    for s in SCENES:
        rows=read(Path(f'output/camera_{s}.csv'))
        for h in (4,8):
            for cond in ['all','swapped']:
                base={t['window']:t for t in rows if t['mode']=='frozen' and int(t['h'])==h}
                change=[t for t in rows if t['mode']=='exchange' and int(t['h'])==h and
                        (cond=='all' or int(t['swapped']))]
                if not change:continue
                pairs=[]
                for t in change:
                    u=base[t['window']]
                    assert u['pixels']==t['pixels']
                    def gain(r):return float(r['gain'])-float(r['harm'])
                    def success(r):return int(r['correct'])-int(r['damaged'])
                    pairs.append([success(t)-success(u),gain(t)-gain(u),int(t['pixels'])])
                a,b,v=np.array(pairs).T
                items.append(dict(scene=s,h=h,condition=cond,windows=len(a),valid=int(v.sum()),
                    won=int((a>0).sum()),lost=int((a<0).sum()),tie=int((a==0).sum()),
                    win_pp=100*a.sum()/v.sum(),capped_gain_cm=100*b.sum()/v.sum()))
    publish(PUB,'quota_probe',items)
    for h in (4,8):
        pick=[q for q in items if q['condition']=='swapped' and q['h']==h]
        print(h,{k:sum(t[k] for t in pick) for k in ['windows','won','lost','tie']})


if __name__=='__main__':
    torch.set_num_threads(1)
    dict(labels=labels,models=models,exchange=exchange)[sys.argv[1]]()
