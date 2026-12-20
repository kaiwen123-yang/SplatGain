"""Pair actual exposures and measure net corrections. Raw frame-level evidence stays private."""
from pathlib import Path
import os,sys,json
import numpy as np
from statistics import mean
from hashlib import sha256
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3j_score import collect
from experiments.v3m_stream import SCENES,GRID,SEEDS
from experiments.v3m_board import ARMS,LIMITED
from splatgain.v3m_gate import GATES
from splatgain.v3_learn_data import DEV,TRAIN

PUB=Path('results/v3m')
DATA=Path(os.environ['DATA'])
COR=Path(os.environ['COR'])
METRICS=['points','mae_cm','capped_cm','ok10_pct','edge10_pct','miss_pct','psnr','ssim','lpips']
COUNTS=['offered','executed','skipped','reviewed','rolled','retained','removed_sources','replayed','unreviewed_tail']
LOCKED=[('rulelock',0)]+[(a,k) for k in SEEDS for a in ('lock','mlplock')]
BASELINES=[('go',0),('source_rule',0)]+[('trace',k) for k in SEEDS]


def tum():
    rows=[]
    policy_keys={(r['arm'],int(r['seed'])):r['model'] for r in read(PUB/'models.csv')}
    policy_keys.update({('v3l',int(r['seed'])):r['model'] for r in read(Path('results/v3l/models.csv')) if r['arm']=='trace'})
    for scene in SCENES:
        clock=None
        seen={}
        for arm,k in BASELINES+GRID+LOCKED:
            out=DATA/'scores'/scene/f'{arm}_{k}'
            r,=read(out/'summary.csv')
            views=read(out/'per_view.csv')
            pairs=[(v['index'],v['valid']) for v in views]
            key=[r[j] for j in ('views','missing','planned','valid','track','queries','writes','gsplat')]+pairs
            if clock is None:clock=key
            if clock!=key or len(pairs)!=int(r['views']):raise ValueError('unpaired camera')
            extra=dict.fromkeys(COUNTS,'')
            if (arm,k) not in BASELINES:
                work=DATA/'maps'/scene/f'{arm}_{k}'
                stamp,=read(work/'sealed.csv')
                net=GATES.get(arm,arm)
                if net in ('noaudit','forced','actor'):net='dual'
                elif net in ('mlpforced','mlpnoaudit','mlpactor'):net='mlp'
                if (stamp['model']!=policy_keys.get((net,k),'') or r['map_sha']!=stamp['output_sha']
                        or stamp['points']!=r['points'] or r['arm']!=arm or
                        stamp['track_sha']!=r['track'] or int(r['seed'])!=k):
                    raise ValueError(('mismatched output',scene,arm,k))
                events=read(work/'events.csv')
                assert len(events)==int(r['writes'])//2
                for t in events:
                    assert (int(t['executed'])+int(t['skipped'])==int(t['offered'])==64
                            and int(t['rolled'])+int(t['retained'])==int(t['executed'])
                            and int(t['rolled'])<=int(t['reviewed'])<=int(t['executed']))
                extra={j:sum(int(t[j]) for t in events) for j in COUNTS}
                if arm in ('forced','mlpforced','directfixed','v3l'):assert extra['skipped']==0
                if arm.endswith('noaudit'):assert extra['reviewed']==extra['rolled']==0
                if arm=='plain':assert extra['executed']==0
            seen[arm,k]=r['map_sha']
            rows.append(dict(scene=scene,arm=arm,seed=k,**{j:r[j] for j in ['planned','views','missing','writes',*METRICS]},
                             **extra,sha=r['map_sha'],queries=r['queries'],per_view=digest(out/'per_view.csv')))
    arms=list(dict.fromkeys(t['arm'] for t in rows))
    byscene=[]
    for scene in SCENES:
        for arm in arms:
            z=[r for r in rows if r['scene']==scene and r['arm']==arm]
            assert set(r['seed'] for r in z) in ({0},set(SEEDS))
            byscene.append(dict(scene=scene,arm=arm,seeds=len(z),views=z[0]['views'],planned=z[0]['planned'],
                                **{q:mean(float(t[q]) for t in z) for q in METRICS}))
    groups=[]
    comparisons=[]
    for label,scenes in [('dev',DEV),('training',TRAIN)]:
        for arm in arms:
            a=[r for r in byscene if r['scene'] in scenes and r['arm']==arm]
            b=[r for r in rows if r['scene'] in scenes and r['arm']==arm]
            stats={k:sum(r[k] for r in b)/a[0]['seeds'] if b[0][k]!='' else '' for k in COUNTS}
            groups.append(dict(split=label,arm=arm,seeds=a[0]['seeds'],views=sum(int(v['views']) for v in a),
                         **{q:mean(t[q] for t in a) for q in METRICS},**stats))
        for subject,controls in [('dual',['direct','mlp','v3l','trace','go','noaudit','forced','noedge','signed',
                                          'short','shuffled','actor','plain']),
                                 ('lock',['mlplock','rulelock','dual','direct']),
                                 ('actor',['mlpactor','direct']),('mlp',['mlpnoaudit','mlpforced'])]:
            for target in controls:
                def matrix(arm,name):
                    lookup={(r['scene'],r['seed']):float(r[name]) for r in rows if r['arm']==arm and r['scene'] in scenes}
                    return np.array([[lookup[s,k if (s,k) in lookup else 0] for k in SEEDS] for s in scenes])
                for q in METRICS[1:]:
                    diff=(matrix(subject,q)-matrix(target,q))*(1 if q in ['ok10_pct','edge10_pct','psnr','ssim'] else -1)
                    comparisons.append(dict(split=label,subject=subject,control=target,metric=q,
                              improvement=diff.mean(),wins=int((diff>0).sum()),pairs=diff.size,
                              scenes_won=int((diff.mean(1)>0).sum()),seeds_won=int((diff.mean(0)>0).sum()),
                              low_scene=diff.mean(1).min(),high_scene=diff.mean(1).max()))
    index={(v['scene'],v['arm'],v['seed']):v for v in rows}
    effects=[]
    for s in SCENES:
        for a,b in [('dual','noaudit'),('mlp','mlpnoaudit'),('direct','directnoaudit')]:
            for k in ([0] if a=='direct' else SEEDS):
                on,off=index[s,a,k],index[s,b,k]
                assert on['queries']==off['queries'] and on['offered']==off['offered']
                effects.append(dict(scene=s,arm=a,seed=k,executed_on=on['executed'],executed_off=off['executed'],
                    rolled=on['rolled'],**{q:(float(on[q])-float(off[q]))*(1 if q in
                    ['ok10_pct','edge10_pct','psnr','ssim'] else -1) for q in METRICS[1:]}))
    publish(PUB,'review_effect',effects)
    for fname,values in [('tum',rows),('by_scene',byscene),('macro',groups),('paired',comparisons)]:
        publish(PUB,fname,values)
    print('maps',len(rows),'new',len(GRID+LOCKED)*len(SCENES),'scored',sum(int(r['views']) for r in rows))
    for q in groups:
        if q['split']=='dev':print(q['arm'],*[round(q[t],5) for t in ['mae_cm','capped_cm','ok10_pct','psnr']],
                       q['skipped'],q['rolled'])


def decisions():
    out=[]
    for n in (1,2,3):
        folder=COR/f'maps/{n}'
        reference=None
        frozen=None
        for r in read(folder/'decisions.csv')+read(folder/'locked.csv'):
            name=r['arm']
            sub=folder/'maps'/name
            meta=json.loads((sub/'done.json').read_text())
            with np.load(sub/'edit.npz') as z:
                ids,acts,withdrawn,undo=[z[q] for q in ('candidates','actions','withdrawals','rolled')]
                if name in GATES:
                    if frozen is None:frozen=z['offers']
                    assert np.array_equal(z['offers'],frozen)
                    mask=np.zeros_like(acts,dtype=bool)
                    np.put_along_axis(mask,frozen,True,axis=1)
                    assert not ((acts>0)&~mask).any()
            assert sha256(ids.astype('<i8').tobytes()).hexdigest()==r['sites']
            if reference is None:reference=r['sites']
            assert (r['sites']==reference)==(name!='oldsite')
            assert (int((acts>0).sum())==int(r['executed']) and int(undo.sum())==int(r['rolled'])
                and ((acts>0).sum(1)<=64).all() and np.array_equal(withdrawn>=0,(acts==1)&~undo))
            out.append(dict(**r,retained=int(r['executed'])-int(r['rolled']),points=meta['points']))
        assert len([v for v in out if int(v['fold'])==n])==len(ARMS)+len(GATES)
    publish(PUB,'edits',out)
    for a in list(ARMS)+list(GATES):
        print(a,*[sum(int(r[q]) for r in out if r['arm']==a) for q in ['executed','skipped','rolled','retained']])


def corridor():
    full=collect(COR/'maps',['trace','go',*ARMS,*GATES],control='trace')
    low=collect(COR/'limit',['limit_'+s for s in LIMITED],control='limit_dual')
    tallies=[]
    for n in (1,2,3):
        baseline=None
        for name in LIMITED:
            path=COR/f'limit/{n}/maps/limit_{name}/done.json'
            info=json.loads(path.read_text())
            test=[info[k] for k in ['ids','inputs','poses','points','extra_points']]
            if baseline is None:baseline=test
            assert baseline==test and info['points']+info['extra_points']<=1250000
        for key in list(ARMS)+list(GATES)+['limit_'+v for v in LIMITED]:
            area='limit' if key.startswith('limit_') else 'maps'
            folder=COR/area/str(n)/'vis'/key
            ref=json.loads((COR/f'maps/{n}/vis/trace/rendered.json').read_text())
            meta=json.loads((folder/'rendered.json').read_text())
            assert all(meta[j]==ref[j] for j in ('inputs','views','K','track','missing','queries','gsplat'))
            r=read(folder/'scores.csv')
            tally={k:sum(int(q[k]) for q in r) for k in ['valid','changed','recovered','damaged']}
            assert sum(int(q['ok10']) for q in r)-sum(int(q['ok10']) for q in
                read(COR/f'maps/{n}/vis/trace/scores.csv'))==tally['recovered']-tally['damaged']
            tallies.append(dict(fold=n,arm=key,**tally))
    publish(PUB,'impact',tallies)
    publish(PUB,'corridor',full+low)
    for r in full+low:
        if not r['fold']:print(r['arm'],*[round(r[v],5) for v in ('mae_cm','ok10_pct','miss_pct','psnr','lpips')])


if __name__=='__main__':dict(tum=tum,decisions=decisions,corridor=corridor)[sys.argv[1]]()
