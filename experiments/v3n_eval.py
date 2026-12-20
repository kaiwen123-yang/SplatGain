"""Separate D57 readout workers. Only load sealed maps and compare query fingerprints."""
from pathlib import Path
import os,sys,time
from experiments.v3n_stream import GRID,SCENES
from experiments.v3m_controls import evaluate,metric,read


def work(slot,count):
    net=metric()
    logs=Path(os.environ['BASE'])/'log'
    from experiments.v3n_coupled import EXTRA
    extra='--coupled' in sys.argv
    from experiments.v3n_stream import REVISIT
    second='--review' in sys.argv
    grid=REVISIT if second else EXTRA if extra else GRID
    which,njobs=('review',6) if second else ('solve',6) if extra else ('map',16)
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
                show=arm in ('joint','mlp','analytic','fusion','fusionmlp','coupledopt') and k in (0,11)
                evaluate(s,arm,k,folder,out,net,save_views=show)
            r,=read(out/'summary.csv')
            seal,=read(folder/'sealed.csv')
            if r['map_sha']!=seal['output_sha']:raise ValueError('foreign readout')
            ref,=read(Path('scores')/s/'go_0/summary.csv')
            if any(r[q]!=ref[q] for q in ('queries','writes','planned','gsplat','track','valid','missing')):
                raise ValueError('changed protocol')
        if missing:
            if len(missing)==len(tasks) and len(list(logs.glob('sgn_'+which+'_*.exit')))==njobs:
                if any(not Path(f'maps/{s}/{a}_{k}/done.json').exists() for s,a,k in missing):
                    raise ValueError('incomplete upstream map')
            time.sleep(5)
        tasks=missing


if __name__=='__main__':work(*map(int,sys.argv[1:3]))
