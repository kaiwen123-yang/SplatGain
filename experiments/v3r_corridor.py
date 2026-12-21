"""Per-fold and pooled statistics. P0/P1 are whole map builds, X0/L0/G1/X1 readouts."""
import os,sys,json
from pathlib import Path
from statistics import mean
import numpy as np
from experiments.v3h_stream_report import read,publish
from experiments.v3j_score import summary
from experiments.v3j_protocol import LAPS,queries
from experiments.v3h_render import digest
from splatgain.v3r_policy import NAMES,MAIN,LIMITED,CROSS
from experiments.v3q_report import quota

C=Path(os.environ['COR'])
PUB=Path(__file__).resolve().parents[1]/'results/v3r'
Q=Path(os.environ['VQ'])
REF=['joint','direct','mlp','go']
MODES=['X0','L0','G1','X1']


def source(n,b,a,m):
    return C/f'score/{n}/{b}/{a}/{m}'


def pool(b,a,m,seals=None,clock=None):
    rows=[]
    data=[]
    for n in LAPS:
        f=source(n,b,a,m)
        t,=read(f/'summary.csv')
        assert t['fold']==str(n) and (t['build'],t['arm'],t['readout'])==(b,a,m)
        assert int(t['missing'])==[1,3,2][n-1]
        if seals is not None:seals.append(t)
        scores=[{k:float(z) for k,z in r.items()} for r in read(f/'scores.csv')]
        assert [int(r['index']) for r in scores]==list(queries(n))
        if clock is not None:
            for key,record in [((n,b),t['track']),((n,m),t['cameras']),((n,),t['inputs']),
                    ((n,b,a),t['model']),((n,'valid'),[r['valid'] for r in scores])]:
                assert clock.setdefault(key,record)==record
        with np.load(f/'grid.npz') as x:
            assert np.array_equal(x['ids'],queries(n))
            assert np.array_equal(x['cells'].sum((2,3)),[[r['valid'],r['ok10']] for r in scores])
        assert abs(summary(scores)['ok10_pct']-float(t['ok10_pct']))<1.e-8
        data+=scores
        def metrics(d):return {k:int(sum(r[k] for r in d)) for k in ('recovered','damaged','changed','ok10')}
        rows.append(dict(build=b,arm=a,readout=m,fold=n,missing=int(t['missing']),geometry=int(t['points']),
              colour=int(t['extra_points']),**metrics(scores),**summary(scores)))
    rows.append(dict(build=b,arm=a,readout=m,fold=0,missing=sum(t['missing'] for t in rows),
        geometry=mean(t['geometry'] for t in rows),colour=mean(t['colour'] for t in rows),**metrics(data),**summary(data)))
    print(b,a,m,round(rows[-1]['ok10_pct'],6),round(rows[-1]['mae_cm'],6),round(rows[-1]['psnr'],5),flush=True)
    return rows


def phase(keys,name):
    clock={}
    raw=[]
    rows=sum([pool(*p,seals=raw,clock=clock) for p in keys],[])
    assert len(raw)==len(keys)*3
    for f in range(4):
        q=[r for r in rows if r['fold']==f]
        assert all(t['ok10']-t['recovered']+t['damaged']==q[0]['ok10']-q[0]['recovered']+q[0]['damaged'] for t in q)
    publish(PUB,name,rows)
    if name=='corridor':
        publish(PUB,'fields',raw)
        split(rows)
        decisions()


def split(rows):
    index={(r['build'],r['arm'],r['readout'],r['fold']):r for r in rows}
    pairs=[]
    for n in range(4):
        for a in REF:
            def get(b,m):return index[b,a,m,n]
            for t in ('ok10_pct','edge10_pct','mae_cm','miss_pct','close_pct','psnr','lpips'):
                x,y=get('P0','X0')[t],get('P0','X1')[t]
                z,v=get('P1','X0')[t],get('P1','X1')[t]
                pairs.append(dict(fold=n,arm=a,metric=t,old=x,new=v,only_camera=y-x,only_rebuild=z-x,
                   interaction=v-y-z+x,rebuild_at_new=v-y,local_old=get('P0','L0')[t],
                   rebuild_at_local=get('P1','L0')[t]-get('P0','L0')[t],
                   new_vs_local=v-get('P0','L0')[t],total=v-x))
    publish(PUB,'decomposition',pairs)


def decisions():
    out=[]
    for n in list(LAPS)+['all']:
        d=C/f'maps/{n}'
        decisions=read(d/'decisions.csv')
        names=REF[:3]+MAIN if n=='all' else NAMES
        assert {v['arm'] for v in decisions}==set(names)
        assert len({t['sites'] for t in decisions})==1
        for row in decisions:
            a=row['arm']
            folder=d/'maps'/a
            events=read(folder/'events.csv')
            with np.load(folder/'edit.npz') as f:
                quota(a,f['actions'],f['kept'],events)
                assert int((f['parents']>=0).sum())==int(row['new'])
                assert int((f['undo']>=0).sum())==int(row['restored'])
                assert np.allclose(np.linalg.norm(f['pose'][:,:3],axis=1)*3,[float(r['mm']) for r in events],atol=1.e-5)
            assert all(int(r['switch'])==int(r['toggle'])+int(r['changed_owner']) for r in events)
            assert int(row['writes'])==64*len(events) and int(row['retained'])==48*len(events)
            for label in [a]+(['limit_'+a] if a in LIMITED and n!='all' else []):
                mode='inside' if n=='all' else 'X1'
                seal,=read(source(n,'P1',label,mode)/'summary.csv')
                w=C/('limit' if label!=a else 'maps')/str(n)/'maps'/label
                assert seal['model']==digest(w/'field.npz') and row['poses']==seal['track']
                if a in LIMITED and n!='all' and label!=a:
                    assert int(seal['points'])+int(seal['extra_points'])<=1250000
            out.append(dict(**row,events=digest(folder/'events.csv'),edits=digest(folder/'edit.npz')))
    publish(PUB,'decisions',out)


def coverage():
    q=[read(source('all','P1',a,'inside')/'summary.csv')[0] for a in REF+MAIN]
    assert len({(r['valid'],r['cameras'],r['track'],r['inputs'],r['K'],r['gsplat']) for r in q})==1
    assert all(int(r['views'])==1158 and int(r['writes'])==3474 and int(r['missing'])==6 for r in q)
    publish(PUB,'coverage',q)
    for r in q:print(r['arm'],r['ok10_pct'],r['mae_cm'],r['psnr'])


if __name__=='__main__':
    a=sys.argv[1]
    if a=='coverage':coverage()
    elif a=='first':phase([('P0','joint',m) for m in MODES],'localization_readout')
    else:
        from experiments.v3r_views import tasks
        jobs=tasks()
        phase(sum([jobs[k] for k in (jobs if a=='corridor' else [a])],[]),a)
