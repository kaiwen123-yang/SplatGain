"""Seal three disjoint map builds, measure score-independent support and edits without opening GT."""
import os,json,numpy as np
from pathlib import Path
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish
from experiments.v3j_protocol import verify
from experiments.v3q_report import quota
from experiments.v3t_board import NAMES,OUT,ROOT
from experiments.v3t_forks import PUB

def run():
    rows=[];action=[]
    for n in (1,2,3):
        info=verify(ROOT/f'paths/{n}')[0]
        q=read(OUT/f'{n}/decisions.csv')
        assert [r['arm'] for r in q]==list(NAMES)
        data={}
        for item in q:
            a=item['arm']
            d=OUT/f'{n}/{a}'
            ev=read(d/'events.csv')
            with np.load(d/'edit.npz') as z:
                quota(a,z['actions'],z['kept'],ev)
                assert np.array_equal((z['parents']>=0).sum(1),(z['kept']>=4).sum(1))
                data[a]=z['actions'],z['kept'],z['pose']
            x,y,T=data[a]
            raw,retained,pose=data['anchor']
            assert len(ev)==info['anchors'] and (item['inputs'],item['poses'])==(info['inputs'],info['poses'])
            assert (item['sites'],item['blocks'])==(q[0]['sites'],q[0]['blocks'])
            counter=lambda z:int((z!=0).any(1).sum())
            action.append(dict(fold=n,arm=a,windows=len(ev),initial=int(item['writes']),kept=int(item['retained']),
                selected=len(ev)-int(item['select_D']),plan_diff=counter(x-raw),final_diff=counter(y-retained),
                pose_diff=int((np.linalg.norm(T-pose,axis=1)>1.e-7).sum()),negative_kept=int(item['negative_kept']),
                structural=int((y>=4).sum()),restorations=int(item['restored'])))
            if a=='anchor':
                with np.load(ROOT/f'maps/{n}/maps/ddd/edit.npz') as old:
                    assert np.array_equal(raw,old['actions']) and np.array_equal(retained,old['kept'])
                continue
            for tag in ('','limit_'):
                m=OUT/f'{n}/{tag}{a}'
                receipt=json.loads((m/'done.json').read_text())
                assert receipt['sites']==item['sites'] and receipt['model']==item['model']
                ref=ROOT/('limit' if tag else 'maps')/str(n)/'maps'
                with np.load(ref/'background.npz') as z:colour=len(z['center'])
                with np.load(m/'field.npz') as z:geometry=len(z['center'])
                assert receipt['points']==geometry
                if tag:
                    baseline=json.loads((ref/'limit_ddd/done.json').read_text())
                    assert receipt['ids']==baseline['ids'] and geometry+colour<=1250000
                rows.append(dict(fold=n,arm=tag+a,source=item['sites'],model=item['model'],anchors=len(ev),
                    geometry=geometry,colour=colour,total=geometry+colour,sha=digest(m/'field.npz')))
    assert len(rows)==30 and len(action)==18
    publish(PUB,'inventory',rows)
    publish(PUB,'behavior',action)
    print('sealed',len(rows),len(action),sum(v['selected'] for v in action if v['arm']=='selective'))

if __name__=='__main__':run()
