"""Seal the already-run eight-solve geometric control before evaluating any trained v3u model."""
import json
from experiments import v3u_eval as evaluation
from experiments.v3u_forks import PUB,DATA,read,publish,digest,SCENES
from experiments.v3u_report import quota
import numpy as np

def run():
    evaluation.JOBS=[('analytic',0)]
    evaluation.run(0,1)
    rows=[]
    for s in SCENES:
        a=DATA/f'maps/{s}/analytic_0'
        v,=read(DATA/f'scores/{s}/analytic_0/summary.csv')
        rec=json.loads((a/'done.json').read_text())
        assert rec['model']=='measured' and rec['output_sha']==v['map_sha'] and rec['writer']==rec['policy']
        assert digest(a/'events.csv')==rec['log']
        events=read(a/'events.csv')
        with np.load(a/'edit.npz') as f:quota('analytic',f['actions'],f['kept'],events)
        rows.append(dict(scene=s,views=v['views'],valid=v['valid'],field=v['map_sha'],track=v['track'],
               windows=sum(1-int(r['tail']) for r in events),acted=sum(r['selected']!='D' for r in events),
               undo=sum(int(r['extra_drop']) for r in events),whole=v['ok10_pct'],edge=v['edge10_pct']))
    assert len(rows)==7
    publish(PUB,'analytic',rows)
if __name__=='__main__':run()
