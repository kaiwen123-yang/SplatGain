"""Compare like budgets and identical queries; evaluate trajectory sensitivity separately."""
from pathlib import Path
from statistics import mean
import numpy as np
import os,json,sys
from experiments.v3r_prefix import DATA,PUB,SCENES,read,publish,SeedMap,digest
from experiments.v3r_controls import REF
from splatgain.v3r_policy import JOBS,MAIN,ARMS,FIELDS as AUDIT,SEEDS
from splatgain.v3_learn_data import TRAIN,DEV
from experiments.v3q_report import quota
FIELDS=('points','mae_cm','capped_cm','ok10_pct','edge10_pct','miss_pct','close_pct','psnr','ssim','lpips','fix_pp','harm_pp')
COUNTS=('writes','rolled','retained','initial_new','new','old','restored','unused','stopped','empty',
        'positive_drop','negative_kept','moved','initial_move','reduced','old_moves','new_moves','tail')
COMPARE={'ttt':['ddd','mmm','joint','direct','mlp','go','plain','dtt','tdt','ttd','mtt','tmt','ttm'],
         'mmm':['mlp','ddd','go'],'ddd':['direct','go'],'joint':['direct','mlp']}


def weights():
    verified={}
    for row in read(PUB.parent/'v3q/models.csv'):
        a,k=row['arm'],int(row['seed'])
        if a not in ('joint','mlp'):continue
        p=DATA/f'fit/{a}_{k}'
        assert digest(p/'model.pt')==row['model'] and digest(p/'steps.csv')==row['trace']
        verified[a,k]=row['model']
    return {(a,k):'+'.join(verified[ARMS[c],k] if c!='d' else 'direct' for c in a) for a,k in JOBS}


def pairs(rows,frames,compare=COMPARE):
    table={(v['scene'],v['arm'],v['seed']):v for v in rows}
    assert len(table)==len(rows)
    for split,scenes in [('dev',DEV),('training',TRAIN)]:
        for a,others in compare.items():
            for b in others:
                left=(scenes[0],a,0) in table
                right=(scenes[0],b,0) in table
                seeds=[0] if left and right else SEEDS
                idx=[[((s,a,0 if left else k),(s,b,0 if right else k)) for k in seeds] for s in scenes]
                for metric in FIELDS[1:]:
                    sign=1. if metric in ('ok10_pct','edge10_pct','psnr','ssim','fix_pp') else -1.
                    d=sign*np.array([[table[x][metric]-table[y][metric] for x,y in row] for row in idx])
                    m=d.mean(1)
                    loo=(m.sum()-m)/(len(m)-1)
                    margin=float(d.mean())
                    more=dict(loo_frame_min='',loo_frame_max='',omit_dominant='')
                    if metric=='ok10_pct':
                        leave=[];single=[]
                        for j,row in enumerate(idx):
                            q=np.mean([frames[x][1]-frames[y][1] for x,y in row],0)
                            support=frames[row[0][0]][0]
                            assert abs(100*q.sum()/support.sum()-m[j])<1.e-8
                            el=100*(q.sum()-q)/(support.sum()-support)
                            single.append(el[np.argmax(abs(el-m[j]))])
                            leave.extend((margin+(el-m[j])/len(m)).tolist())
                        more=dict(loo_frame_min=min(leave),loo_frame_max=max(leave),omit_dominant=mean(single))
                    won=int((d.mean(0)>0).sum())
                    yield dict(split=split,arm=a,control=b,metric=metric,improvement=margin,wins=int((d>0).sum()),
                        total=d.size,scenes_won=int((m>0).sum()),seeds_won=won,seeds=len(seeds),
                        no_desk2=loo[scenes.index('1_desk2')] if split=='dev' else '',loo_min=min(loo),loo_max=max(loo),
                        stable=int(margin>0 and (m>0).sum()>len(m)/2 and won>len(seeds)/2 and min(loo)>0),**more)


def tum(short=False):
    jobs=[(a,k) for a,k in JOBS if a in MAIN or not short]
    labels={a for a,k in jobs+REF}
    controls={k:[a for a in group if a in labels] for k,group in COMPARE.items()}
    models=weights()
    scores=[];seals=[];cost=[];pixels=[];frames={};depth=[]
    bitcount=np.array([int(k).bit_count() for k in range(256)],'u1')
    for s in SCENES:
        common=None
        matched=None
        def masks(a,k):return np.fromfile(DATA/f'scores/{s}/{a}_{k}/correct.bin',dtype='u1')
        refs={(a,k):masks(a,k) for a,k in REF+jobs if a in MAIN or (a,k) in REF}
        for a,k in REF+jobs:
            folder=DATA/f'scores/{s}/{a}_{k}'
            v,=read(folder/'summary.csv')
            assert v['scene']==s and v['arm']==a and int(v['seed'])==k
            t=read(folder/'per_view.csv')
            clock=[v[x] for x in ('queries','track','writes','valid','gsplat','planned','missing','views')]+[(z['index'],z['valid']) for z in t]
            if common is None:common=clock
            assert common==clock and len(t)+int(v['missing'])==int(v['planned'])
            def total(j):return sum(int(z[j]) for z in t)
            assert total('valid')==sum(total(q) for q in ('ok10','close','distant','miss'))
            assert total('ok10')==sum(total(q+'_ok10') for q in ('near','middle','far'))
            depth.append(dict(scene=s,arm=a,seed=k,**{q:total(q) for q in ('valid','close','distant','miss','ok10','edge','edge10',
                  'near','near_ok10','middle','middle_ok10','far','far_ok10','severe')}))
            bits=masks(a,k)
            assert int(bitcount[bits].sum())==total('ok10')
            valid=total('valid')
            frames[s,a,k]=np.array([[int(r[name]) for r in t] for name in ('valid','ok10')])
            def compare(b,seed):
                base=refs[b,seed]
                fix=int(bitcount[bits&~base].sum());harm=int(bitcount[base&~bits].sum())
                assert fix-harm==total('ok10')-int(bitcount[base].sum())
                pixels.append(dict(scene=s,arm=a,seed=k,reference=b,reference_seed=seed,valid=valid,corrected=fix,damaged=harm,
                                   positive_pp=100*fix/valid,negative_pp=100*harm/valid,net_pp=100*(fix-harm)/valid))
                return 100*fix/valid,100*harm/valid
            fix,harm=compare('plain',0)
            for b in ('joint','mlp','ttt','mmm'):
                for j in SEEDS if k==0 else [k]:compare(b,j)
            for b in ('direct','ddd'):compare(b,0)
            extra={j:'' for j in (*COUNTS,'windows','mature','tail_writes','tail_new','tail_empty','supported','avg_mm','cap')}
            if (a,k) not in REF:
                d=DATA/f'maps/{s}/{a}_{k}'
                m=json.loads((d/'done.json').read_text())
                assert m['track_sha']==v['track'] and m['model']==models[a,k]
                assert digest(d/'events.csv')==m['log'] and digest(d/'edit.npz')==m['edit']
                field=SeedMap.load(d/'map.npz')
                assert field.fingerprint==m['output_sha']==v['map_sha']
                ev=read(d/'events.csv')
                assert len(ev)==field.frames//2 and [int(z['tail']) for z in ev]==[0]*(len(ev)-1)+[1]
                with np.load(d/'edit.npz') as z:
                    quota(a,z['actions'],z['kept'],ev)
                    xyz=z['child']
                    assert len(xyz)==len(np.unique(xyz[:,1]))==sum(int(q['new']) for q in ev)
                    assert np.all((xyz[:,1]>xyz[:,2])&(xyz[:,3]<=xyz[:,0]))
                    assert np.isfinite(z['pose']).all()
                    assert np.allclose(np.linalg.norm(z['pose'][:,:3],axis=1)*3,[float(r['mm']) for r in ev],atol=1.e-5)
                    extra['supported']=int((field.counts[xyz[:,1]]>1).sum())
                trace=[(z['index'],z['writes'],z['retained']) for z in ev]
                if matched is None:matched=trace
                assert matched==trace
                for r in ev:
                    assert int(r['visible'])>=int(r['switch'])==int(r['changed_owner'])+int(r['toggle'])
                    assert int(r['refined'])<=int(r['relinearized'])<=int(int(r['switch'])>0)
                extra.update({t:sum(float(r[t]) for r in ev) for t in (*AUDIT,*('initial_'+q for q in AUDIT))})
                extra.update({t:sum(int(r[t]) for r in ev) for t in COUNTS})
                extra.update(windows=len(ev),mature=sum(int(r['retained']) for r in ev[:-1]),tail_writes=int(ev[-1]['writes']),tail_new=int(ev[-1]['new']),tail_empty=int(ev[-1]['empty']),
                       avg_mm=mean(float(q['mm']) for q in ev[:-1]),cap=sum(float(r['mm'])>2.9999 for r in ev))
                seals.append(dict(scene=s,arm=a,seed=k,map_sha=m['output_sha'],weights=m['model'],edit=m['edit'],
                     events=m['log'],queries=v['queries'],score=digest(folder/'per_view.csv'),policy=m['policy'],writer=m['writer']))
                cost.append(dict(scene=s,arm=a,seed=k,split='training' if s in TRAIN else 'dev',protocol='strict',
                     **extra))
            scores.append(dict(scene=s,arm=a,seed=k,views=len(t),planned=int(v['planned']),missing=int(v['missing']),
                    sensors=int(v['writes']),**{q:float(v[q]) for q in FIELDS[:-2]},fix_pp=fix,harm_pp=harm,sha=v['map_sha']))
        print('verified',s,len(REF+jobs),flush=True)
    assert len(scores)==7*len(REF+jobs) and len(cost)==len(seals)==7*len(jobs)
    order=list(dict.fromkeys(v['arm'] for v in scores))
    scene=[];macro=[]
    for s in SCENES:
        for a in order:
            q=[v for v in scores if v['arm']==a and v['scene']==s]
            assert {v['seed'] for v in q} in ({0},set(SEEDS))
            scene.append(dict(scene=s,arm=a,seeds=len(q),views=q[0]['views'],planned=q[0]['planned'],**{k:mean(t[k] for t in q) for k in FIELDS}))
    for split,scenes in [('dev',DEV),('training',TRAIN)]:
        for a in order:
            q=[v for v in scene if v['arm']==a and v['scene'] in scenes]
            z=[v for v in cost if v['arm']==a and v['scene'] in scenes]
            n=q[0]['seeds']
            macro.append(dict(split=split,arm=a,seeds=n,views=sum(v['views'] for v in q),**{k:mean(v[k] for v in q) for k in FIELDS},
                   **{k:sum(v[k] for v in z)/n if z else '' for k in (*COUNTS,'mature','windows','tail_writes','supported','cap')}))
    if short:
        publish(PUB,'primary',macro)
        publish(PUB,'primary_check',list(pairs(scores,frames,controls)))
        return
    for f,rows in [('tum',scores),('macro',macro),('by_scene',scene),('seals',seals),('pixels',pixels),
                   ('cost',cost),('depth',depth),('paired',list(pairs(scores,frames,controls)))]:publish(PUB,f,rows)
    print('evaluations',len(scores),'new',len(seals),'readouts',sum(v['views'] for v in scores))
    for v in macro:
        if v['split']=='dev':print(v['arm'],*[round(v[k],6) for k in ('ok10_pct','mae_cm','psnr','fix_pp','harm_pp')])


if __name__=='__main__':tum('--primary' in sys.argv)
