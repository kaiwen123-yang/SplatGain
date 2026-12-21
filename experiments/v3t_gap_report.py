"""Exploratory eight-write gap. This analysis cannot select the primary model."""
from statistics import mean
from pathlib import Path
import os,json,numpy as np
from experiments.v3t_forks import PUB,read,publish,DATA,SCENES,TRAIN,digest
from experiments.v3t_spacing import JOBS,PAIRS,SEEDS
from experiments.v3q_report import quota
from experiments.v3l_score import query_list,measured

def run():
    os.chdir(DATA)
    rows=[]
    for scene in SCENES:
        fr=[(i,r) for i,r in query_list(scene) if r.pose is not None]
        # Preserve per-view bit padding when intersecting two packed score masks.
        edge=[];interior=[]
        for i,x in fr:
            _,z,e=measured(x)
            edge.append(np.packbits(e))
            interior.append(np.packbits(~e))
        edge=np.concatenate(edge)
        interior=np.concatenate(interior)
        count=lambda t:int(np.unpackbits(t).sum())
        assert not (edge&interior).any()
        n,m=count(edge),count(interior)
        def bits(root):return np.fromfile(root/'correct.bin',dtype='u1')
        common=bits(Path(os.environ['VR'])/f'run/scores/{scene}/plain_0')
        control=bits(Path(os.environ['VR'])/f'run/scores/{scene}/ddd_0')
        for a,k in JOBS:
            folder=DATA/f'scores/{scene}/{a}_{k}'
            own=DATA/f'maps/{scene}/{a}_{k}'
            baseline=DATA/f'scores/{scene}/{PAIRS[a]}_{k}'
            q,=read(folder/'summary.csv')
            p,=read(baseline/'summary.csv')
            assert all(p[j]==q[j] for j in ('track','queries','views','missing','valid','writes','gsplat'))
            ledger=read(own/'events.csv')
            spec=json.loads((own/'done.json').read_text())
            assert spec['log']==digest(own/'events.csv') and spec['edit']==digest(own/'edit.npz')
            assert spec['output_sha']==q['map_sha']
            assert spec['model']==digest(DATA/f'fit/{PAIRS[a]}_{k}/model.pt')
            with np.load(own/'edit.npz') as z:quota(a,z['actions'],z['kept'],ledger)
            t,b=bits(folder),bits(baseline)
            assert n+m==int(q['valid']) and abs(100*count(t&edge)/n-float(q['edge10_pct']))<1.e-7
            assert abs(100*count(t)/(n+m)-float(q['ok10_pct']))<1.e-7
            before=sum(r['offered']!='D' for r in ledger)
            after=sum(r['selected']!='D' for r in ledger)
            assert 0<=after<=before
            active=[2*t+1 for t,r in enumerate(ledger) if r['selected']!='D']
            assert all(j-i>=8 for i,j in zip(active,active[1:]))
            plain=read(DATA/f'maps/{scene}/{PAIRS[a]}_{k}/events.csv')
            assert len(plain)==len(ledger)
            for x,z in zip(ledger,plain,strict=True):
                # Only compare the same histories. Once the first suppression is applied they diverge.
                assert x['source']==z['source'] and x['offered']==z['selected']
                if x['selected']!=x['offered']:break
            else:assert p['map_sha']==q['map_sha']
            rows.append(dict(scene=scene,seed=k,arm=a,windows=len(ledger)-1,offered=before,accepted=after,
                   image=q['map_sha'],**{j:float(q[j]) for j in ('ok10_pct','mae_cm','edge10_pct','psnr','miss_pct','lpips')},
                   interior_harm=100*count(common&~t&interior)/m,
                   change_vs_D=100*(count(t)-count(control))/(n+m),
                   change_vs_model=100*(count(t)-count(b))/(n+m),
                   edge_change=100*(count(t&edge)-count(b&edge))/n,
                   harm_change=100*(count(common&~t&interior)-count(common&~b&interior))/m))
    assert len(rows)==42
    out=[]
    for split in ('dev','training'):
        for a in PAIRS:
            q=[r for r in rows if r['arm']==a and (r['scene'] in TRAIN)==(split=='training')]
            out.append(dict(split=split,arm=a,**{k:sum(t[k] for t in q) for k in ('windows','offered','accepted')},
                        **{k:mean(t[k] for t in q) for k in ('ok10_pct','mae_cm','edge10_pct','psnr','miss_pct','lpips',
                                 'interior_harm','change_vs_D','change_vs_model','edge_change','harm_change')}))
            print(out[-1])
    publish(PUB,'gap_details',rows)
    publish(PUB,'gap_macro',out)
if __name__=='__main__':run()
