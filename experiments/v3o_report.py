"""Account for attempts, abstention, rollback, delivered edits, and held query pairing."""
from pathlib import Path
from statistics import mean
import os,json,sys
import numpy as np
from hashlib import sha256
from experiments.v3o_stream import GRID,EXTRA,SEEDS,SCENES,name,VARY
from experiments.v3o_board import ARMS,LIMITED
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3j_score import collect
from splatgain.v3_learn_data import DEV,TRAIN

ROOT=Path('results/v3o')
EXTENDED='--all' in sys.argv
if EXTENDED:
    from experiments.v3o_extension import JOBS,NAMES
    ARMS=ARMS+NAMES
    GRID=GRID+JOBS
DATA=Path(os.environ['DATA'])
COR=Path(os.environ['COR'])
REF=[('go',0)]+[(a,k) for a in ('dual','joint') for k in SEEDS]
FIELDS=('points','mae_cm','capped_cm','ok10_pct','edge10_pct','miss_pct','psnr','ssim','lpips')
STATS=('writes','waiting','rolled','retained','switches','positive','negative','positive_uids','negative_kept',
       'joint','groups','removed','kept_2','kept_4','kept_6','kept_8','admitted','pre_admitted')


def weights():
    w={(r['arm'],int(r['seed'])):r['model'] for r in read(ROOT/'models.csv')}
    if EXTENDED:w.update({(r['arm'],int(r['seed'])):r['model'] for r in read(ROOT/'extra_models.csv')})
    w['direct',0]=''
    return w


def paired(rows):
    for split,scenes in [('dev',DEV),('training',TRAIN)]:
        pos={'ok10_pct','edge10_pct','psnr','ssim'}
        for subject,controls in [
            ('surface',['direct','mlp','joint','dual','go','passive','early','shuffled','local','blind','pair','wait']),
            ('wait',['mlpwait','directwait','surface']),
            ('trust',['surface','mlptrust','directtrust','cap20','cap5','cap1']),
            ('synchronized',['trust','directsync','mlpsync','surface']),
            ('cap1',['cap5','cap20','surface']),('cap5',['cap20','surface'])]+([('dense',['densemlp','surface','mlp','passive','direct','joint'])] if EXTENDED else []):
            for base in controls:
                def seeds(a):return {r['seed'] for r in rows if r['arm']==a}
                I,J=seeds(subject),seeds(base)
                if 0 in I:indices=J
                elif 0 in J:indices=I
                else:indices=I&J
                if not indices:raise ValueError('unmatched seeds')
                ids=sorted(indices)
                def matrix(a,k):
                    q={(r['scene'],r['seed']):float(r[k]) for r in rows if r['arm']==a}
                    return np.array([[q[s,i if (s,i) in q else 0] for i in ids] for s in scenes])
                for k in FIELDS[1:]:
                    d=(matrix(subject,k)-matrix(base,k))*(1. if k in pos else -1.)
                    m=d.mean(1)
                    yield dict(split=split,arm=subject,control=base,metric=k,improvement=d.mean(),
                       wins=int((d>0).sum()),cells=d.size,scenes_won=int((m>0).sum()),
                       seeds_won=int((d.mean(0)>0).sum()),seeds=len(ids),
                       loo_min=min(np.delete(m,j).mean() for j in range(len(m))))


def tum():
    bank=weights()
    rows=[]
    verification=[]
    for s in SCENES:
        camera=None
        budget=None
        for a,k in REF+GRID+EXTRA:
            z=DATA/f'scores/{s}/{a}_{k}'
            r,=read(z/'summary.csv')
            v=read(z/'per_view.csv')
            key=[r[t] for t in ['track','queries','planned','missing','views','valid','writes','gsplat']]+[(p['index'],p['valid']) for p in v]
            if camera is None:camera=key
            if (key!=camera or r['scene']!=s or r['arm']!=a or int(r['seed'])!=k or
                    len(v)+int(r['missing'])!=int(r['planned'])):raise ValueError('camera')
            logs=dict.fromkeys(STATS+('windows','tail','tail_writes','shift_mm','saturated','approval_pct','mature_retained'),'')
            if (a,k) not in REF:
                d=DATA/f'maps/{s}/{a}_{k}'
                m,=read(d/'sealed.csv')
                if m['model']!=bank[name(a),k] or m['output_sha']!=r['map_sha'] or m['track_sha']!=r['track']:
                    raise ValueError(('wrong model',s,a,k))
                e=read(d/'events.csv')
                assert len(e)==int(r['writes'])//2
                for j,t in enumerate(e):
                    assert int(t['opportunities'])==64 and int(t['waiting'])+int(t['writes'])==64
                    assert int(t['writes'])-int(t['rolled'])==int(t['retained'])
                    assert sum(i*int(t[f'kept_{i}']) for i in (2,4,6,8))==int(t['retained'])
                    assert int(t['tail'])==(j==len(e)-1)
                    if j<len(e)-1:assert int(t['retained'])==48
                    if not a.endswith('wait'):assert int(t['writes'])==64
                if not a.endswith('wait'):
                    pattern=[(t['index'],t['writes'],t['rolled'],t['retained']) for t in e]
                    if budget is None:budget=pattern
                    assert pattern==budget
                active=e[:-1]
                logs.update({t:sum(int(q.get(t,0)) for q in e) for t in STATS})
                logs.update(windows=len(e),tail=1,tail_writes=int(e[-1]['writes']),
                         mature_retained=sum(int(t['retained']) for t in active),
                         shift_mm=mean(float(q['shift_mm']) for q in active),
                         saturated=sum(float(q['shift_mm'])>=19.999 for q in active),
                         approval_pct=100*mean(int(q['admitted']) for q in active))
                verification.append(dict(scene=s,arm=a,seed=k,weights=m['model'],log=digest(d/'events.csv'),
                     queries=r['queries'],field=r['map_sha'],score=digest(z/'per_view.csv')))
            rows.append(dict(scene=s,arm=a,seed=k,planned=r['planned'],views=r['views'],missing=r['missing'],
                  sensors=r['writes'],**{t:float(r[t]) for t in FIELDS},**logs,sha=r['map_sha'],queries=r['queries']))
    groups=list(dict.fromkeys(r['arm'] for r in rows))
    byscene=[]
    macro=[]
    for s in SCENES:
        for a in groups:
            q=[v for v in rows if v['scene']==s and v['arm']==a]
            assert {r['seed'] for r in q} in ({0},{11},set(SEEDS))
            byscene.append(dict(scene=s,arm=a,seeds=len(q),views=q[0]['views'],planned=q[0]['planned'],
                          **{k:mean(r[k] for r in q) for k in FIELDS}))
    for split,scenes in [('dev',DEV),('training',TRAIN)]:
        for a in groups:
            q=[v for v in byscene if v['scene'] in scenes and v['arm']==a]
            z=[v for v in rows if v['scene'] in scenes and v['arm']==a]
            count=q[0]['seeds']
            total={k:sum(r[k] for r in z)/count if z[0][k]!='' else '' for k in STATS+('windows','tail_writes','mature_retained')}
            macro.append(dict(split=split,arm=a,seeds=count,views=sum(int(v['views']) for v in q),
                         **{k:mean(r[k] for r in q) for k in FIELDS},**total))
    assert len(rows)==(434 if EXTENDED else 392) and len(verification)==(385 if EXTENDED else 343)
    for filename,items in [('tum',rows),('by_scene',byscene),('macro',macro),('paired',list(paired(rows))),('seals',verification)]:
        publish(ROOT,filename,items)
    for r in macro:
        if r['split']=='dev':print(r['arm'],*[round(r[k],6) for k in ('mae_cm','ok10_pct','miss_pct','psnr')])
    print('states',len(rows),len(verification),'scored',sum(int(r['views']) for r in rows),flush=True)


def decisions():
    bank=weights()
    rows=[]
    for n in [1,2,3]:
        work=COR/f'maps/{n}'
        reference=None
        sites=None
        for r in read(work/'decisions.csv')+(read(work/'dense_decisions.csv') if EXTENDED else []):
            a=r['arm']
            assert r['model']==bank[name(a),0 if name(a)=='direct' else 11]
            with np.load(work/'maps'/a/'edit.npz') as d:
                w=d['weights']
                stage,keep=d['actions'],d['kept']
                owner=d['owner']
                count=(w*(stage>=0)).sum(1)*2
                assert np.all((count>=48)&(count<=64))
                if not a.endswith('wait'):assert np.all(count==64)
                assert ((w*(keep>=0)).sum(1)*2==48).all() and ((keep<0)|(stage==keep)).all()
                assert int((d['withdrawn']>=0).sum())==int(r['removed'])
                assert int(r['writes'])==count.sum() and int(r['writes'])-int(r['rolled'])==int(r['retained'])
                assert np.array_equal(owner[:,::2],owner[:,1::2]) and sha256(owner.tobytes()).hexdigest()==r['membership']
                if a=='pair':assert (w<=1).all()
            if reference is None:reference=r['membership'];sites=r['sites']
            assert (reference==r['membership'])==(a!='pair') and sites==r['sites']
            rows.append(r)
    assert len(rows)==3*len(ARMS)
    publish(ROOT,'edits',rows)
    for a in ARMS:
        z=[q for q in rows if q['arm']==a]
        print(a,*[sum(int(r[k]) for r in z) for k in ('writes','rolled','retained','kept_2','kept_4','kept_6','kept_8')])


def corridor():
    full=collect(COR/'maps',['dual','joint','go',*ARMS],control='joint')
    limit=collect(COR/'limit',['limit_'+s for s in LIMITED],control='limit_surface')
    change=[]
    for n in [1,2,3]:
        source=COR/f'maps/{n}/vis/joint'
        ref=json.loads((source/'rendered.json').read_text())
        common=sum(int(v['ok10']) for v in read(source/'scores.csv'))
        quota=None
        for a in list(ARMS)+['limit_'+k for k in LIMITED]:
            base=COR/('limit' if a.startswith('limit_') else 'maps')/str(n)
            z=base/'vis'/a
            m=json.loads((z/'rendered.json').read_text())
            assert all(m[k]==ref[k] for k in ('inputs','track','views','K','gsplat','missing','queries'))
            if a.startswith('limit_'):
                h=json.loads((base/'maps'/a/'done.json').read_text())
                key=[h[k] for k in ('ids','sites','points','extra_points')]
                if quota is None:quota=key
                assert quota==key and h['points']+h['extra_points']<=1250000
            t=read(z/'scores.csv')
            v={k:sum(int(q[k]) for q in t) for k in ('valid','changed','recovered','damaged','ok10')}
            assert v['ok10']-common==v['recovered']-v['damaged']
            change.append(dict(fold=n,arm=a,**v))
    publish(ROOT,'corridor',full+limit)
    publish(ROOT,'impact',change)
    for r in full+limit:
        if not r['fold']:print(r['arm'],*[round(r[k],6) for k in ('mae_cm','ok10_pct','miss_pct','psnr')])


def pixels():
    rows=sum([read(DATA/f'output/gains_{s}.csv') for s in SCENES],[])
    stats=[]
    for split,scenes in [('dev',DEV),('training',TRAIN)]:
        for a,ref in sorted({(r['arm'],r['reference']) for r in rows}):
            part=[r for r in rows if r['scene'] in scenes and r['arm']==a and r['reference']==ref]
            assert len(part) in (len(scenes),3*len(scenes))
            stats.append(dict(split=split,arm=a,reference=ref,**{q:mean(float(t[q]) for t in part)
                           for q in ('positive_pp','negative_pp','net_pp')}))
    publish(ROOT,'pixels',rows)
    publish(ROOT,'mean_pixels',stats)
    for r in stats:
        if r['split']=='dev' and r['reference']=='plain':print(r['arm'],r['positive_pp'],r['negative_pp'])


if __name__=='__main__':dict(tum=tum,decisions=decisions,corridor=corridor,pixels=pixels)[sys.argv[1]]()
