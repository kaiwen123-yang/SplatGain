"""Separate D57 readout workers. Only load sealed maps and compare query fingerprints."""
from pathlib import Path
import os,sys,time
from experiments.v3m_stream import GRID,SCENES
from experiments.v3m_controls import evaluate,metric,read


def work(slot,count,extra=False):
    net=metric()
    logs=Path(os.environ['BASE'])/'log'
    grid=([('rulelock',0)]+[(a,k) for k in (11,29,47) for a in ('lock','mlplock')]) if extra else GRID
    if '--direct-check' in sys.argv:grid=[('direct',0)]
    tasks=[(s,arm,k) for arm,k in grid for s in SCENES][slot::count]
    while tasks:
        missing=[]
        for s,arm,k in tasks:
            out=Path('scores')/s/f'{arm}_{k}'
            folder=Path('maps')/s/f'{arm}_{k}'
            if not (folder/'done.json').exists():
                missing.append((s,arm,k))
                continue
            if not (out/'summary.csv').exists():
                out.mkdir(exist_ok=True,parents=True)
                show=arm in ('dual','mlp','direct','v3l') and k in (0,11)
                evaluate(s,arm,k,folder,out,net,save_views=show)
            r,=read(out/'summary.csv')
            seal,=read(folder/'sealed.csv')
            if r['map_sha']!=seal['output_sha']:raise ValueError('foreign readout')
            ref,=read(Path('scores')/s/'go_0/summary.csv')
            if any(r[q]!=ref[q] for q in ('queries','writes','planned','gsplat','track','valid','missing')):
                raise ValueError('changed protocol')
        if missing:
            if len(missing)==len(tasks) and len(list(logs.glob('sgm_lock_*.exit' if extra else 'sgm_map_*.exit')))==(5 if extra else 15):
                if any(not Path(f'maps/{s}/{a}_{k}/done.json').exists() for s,a,k in missing):
                    raise ValueError('incomplete upstream map')
            time.sleep(5)
        tasks=missing


if __name__=='__main__':work(*map(int,sys.argv[1:3]),'--locked' in sys.argv)
