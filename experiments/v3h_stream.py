"""Persistent editing, delay/withdrawal and full-image scoring on fixed TUM tracks."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import json
import os
import traceback
import tempfile

from experiments.v3b_learn_run import read, run, score
from splatgain.v3h_learn import ARMS, load

SCENES=('1_desk','1_xyz','1_desk2','1_room')


def replay(job):
    import cv2
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    fit,scene,arm,seed,dest=job
    track=Path('tracks')/f'{scene}.csv'
    model=None if arm=='seed' else fit/f'{arm}_{seed}'/'model.pt'
    where=dest/scene
    where.mkdir(exist_ok=True,parents=True)
    name='seed' if model is None else f'{arm}_{seed}'
    final=where/name
    key=dict(scene=scene,arm=arm,seed=seed,track=sha256(track.read_bytes()).hexdigest(),
             model=sha256(model.read_bytes()).hexdigest() if model else '')
    if final.exists():
        if (json.loads((final/'done.json').read_text())!=key or
                not (final/'scores.csv').is_file() or not (final/'map.npz').is_file()):
            raise ValueError('stale stage')
        return name
    stage=Path(tempfile.mkdtemp(dir=where,prefix=name+'_'))
    args=SimpleNamespace(root=Path('data'),scene=scene,arm=arm,seed=seed,track=track,model=model,
                         policy='full',device='cpu',budget=16,folder=stage,reference=where/'seed')
    with (stage/'progress.log').open('w') as f:
        from contextlib import redirect_stdout
        with redirect_stdout(f):
            result=run(args,stage,loader=load)
            score(args,result)
    rows=read(stage/'scores.csv')
    if (not len(rows) or len(rows)%2 or any(r['scored']!='1' for r in rows)
            or len({(r['readout'],r['index']) for r in rows})!=len(rows)):
        raise ValueError('incomplete query set')
    (stage/'done.json').write_text(json.dumps(key))
    stage.rename(final)
    return name


def queue(fit,out,workers):
    errors=[]
    jobs=[(fit,s,'seed',0,out) for s in SCENES]
    with ProcessPoolExecutor(workers) as pool:
        futures={pool.submit(replay,j):j for j in jobs}
        for task in as_completed(list(futures)):
            _,scene,_,_,_=futures[task]
            try:
                print(scene,task.result(),'ready',flush=True)
            except Exception:
                errors.append(scene)
                traceback.print_exc()
                continue
            for seed in (11,29,47):
                for arm in ARMS:
                    j=fit,scene,arm,seed,out
                    futures[pool.submit(replay,j)]=j
        for task in as_completed([t for t,j in futures.items() if j[2]!='seed']):
            try:
                print(futures[task][1],task.result(),'ready',flush=True)
            except Exception:
                errors.append(str(futures[task][1:4]))
                traceback.print_exc()
    if errors or len(futures)!=76:
        raise RuntimeError(errors)
    (out/'complete').write_text('76 terminal maps scored\n')


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('fit',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--workers',type=int,default=6)
    queue(**vars(ap.parse_args()))
