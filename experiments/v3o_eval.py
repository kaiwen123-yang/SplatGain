"""Separate D57 readout workers. Only load sealed maps and compare query fingerprints."""
from pathlib import Path
import os,sys,time
from experiments.v3o_stream import GRID,EXTRA,SCENES
from experiments.v3o_controls import evaluate,metric,read


def work(slot,count):
    net=metric()
    logs=Path(os.environ['BASE'])/'log'
    sync='--sync' in sys.argv
    grid=EXTRA if sync else GRID
    which,njobs=('sync',6) if sync else ('map',18)
    if '--dense' in sys.argv:
        from experiments.v3o_extension import JOBS
        grid=JOBS
        which,njobs='new',6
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
                show=arm in ('surface','mlp','direct','wait','trust','synchronized') and k in (0,11)
                evaluate(s,arm,k,folder,out,net,save_views=show)
            r,=read(out/'summary.csv')
            seal,=read(folder/'sealed.csv')
            if r['map_sha']!=seal['output_sha']:raise ValueError('foreign readout')
            ref,=read(Path('scores')/s/'go_0/summary.csv')
            if any(r[q]!=ref[q] for q in ('queries','writes','planned','gsplat','track','valid','missing')):
                raise ValueError('changed protocol')
        if missing:
            if len(missing)==len(tasks) and len(list(logs.glob('sgo_'+which+'_*.exit')))==njobs:
                if any(not Path(f'maps/{s}/{a}_{k}/done.json').exists() for s,a,k in missing):
                    raise ValueError('incomplete upstream map')
            time.sleep(5)
        tasks=missing


if __name__=='__main__':work(*map(int,sys.argv[1:3]))
