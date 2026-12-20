"""Deterministic analytic, Adam-8 and damped GN references for the same C0 trajectories."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile

from experiments.v3b_learn_run import run, score
from experiments.v3h_stream_report import SCENES, read, aggregate, publish

ARMS=('analytic','adam','lm')


def reference(task):
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    scene,name,maps,folder=task
    base=maps/scene/'seed'
    seal,=read(base/'sealed.csv')
    record=read(base/'scores.csv')
    final=folder/f'{scene}_{name}'
    if not final.is_dir():
        stage=Path(tempfile.mkdtemp(prefix=final.name+'_',dir=folder))
        args=SimpleNamespace(root=Path('data'),scene=scene,arm=name,seed=0,
                             track=Path('tracks')/(scene+'.csv'),model=None,policy='full',
                             device='cpu',budget=16,folder=stage,reference=base)
        model=run(args,stage)
        score(args,model)
        stage.rename(final)
    row,=read(final/'sealed.csv')
    if (row['arm']!=name or any(row[k]!=seal[k] for k in ('track_sha','scene','writes','planned'))):
        raise ValueError('mismatched fusion pass')
    data=read(final/'scores.csv')
    results=[]
    for mode in ('raw','bounded'):
        select=lambda a:[r for r in a if r['readout']==mode]
        metrics=aggregate(select(data),select(record))
        results.append(dict(scene=scene,method=name,readout=mode,writes=row['writes'],planned=row['planned'],
                            points=row['points'],track_sha=row['track_sha'],output_sha=row['output_sha'],**metrics))
    return results


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('maps',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    jobs=[(s,name,a.maps,a.out) for s in ('1_room','1_xyz','1_desk','1_desk2') for name in ARMS]
    with ProcessPoolExecutor(3) as pool:
        rows=[r for result in pool.map(reference,jobs) for r in result]
    if len(rows)!=24 or set(r['scene'] for r in rows)!=set(SCENES):
        raise ValueError('incomplete controls')
    publish(a.out,'solvers',rows)
    print('all matched controls complete')
