"""Leave out a whole corridor traversal before candidate construction. Common poses only."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import os
from hashlib import sha256
import numpy as np

from experiments.v3e_measure import FRAMES,SECTIONS
from experiments.v3h_common import export,check,read
from experiments.v3h_inputs import writes

LAPS={n:(lo,hi) for n,(_,lo,hi) in enumerate(SECTIONS[2:5],1)}


def lap(i):
    return next((n for n,(a,b) in LAPS.items() if a<=i<b),0)


def keep(fold):
    if fold not in LAPS and fold!='all':
        raise ValueError('unknown holdout')
    return [i for i in range(10204) if lap(i) not in (0,fold) and i%8 in (0,3,6)]


def queries(fold):
    return [i for i in FRAMES if lap(i)==fold]


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def poses(path,keys):
    with np.load(path) as x:
        ids=x['ids']
        if not (np.diff(ids)>0).all() or (ids%8==4).any():
            raise ValueError('invalid pose ids')
        idx=np.searchsorted(ids,keys)
        if not np.array_equal(ids[idx],keys):
            raise ValueError('missing poses')
        T=x['poses'][idx]
    if (not np.isfinite(T).all() or not np.allclose(np.linalg.det(T[:,:3,:3]),1.) or
            not np.allclose(T[:,3], [0,0,0,1])):
        raise ValueError('invalid poses')
    return T


def prepare(fold,sensors,frames,old,track,out):
    src=sensors/'list.csv'
    if (frames/'sealed').read_text().strip()!=digest(src):
        raise ValueError('cache must be sealed')
    full=read(src)
    writes(full)
    rows=[r for r in full if int(r['map']) and lap(int(r['id'])) not in (0,fold)]
    keys=keep(fold)
    if [int(r['id']) for r in rows]!=keys:
        raise ValueError('incorrect split')
    out.mkdir(exist_ok=False,parents=True)
    with (out/'list.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (out/'K.npy').write_bytes((sensors/'K.npy').read_bytes())
    for name,path in [('prior',old),('track',track)]:
        np.savez(out/(name+'.npz'),ids=keys,poses=poses(path,keys))
    d=out/'frames'
    d.mkdir()
    for i in keys:
        os.link(frames/str(i),d/str(i))
    (d/'sealed').write_text(digest(out/'list.csv'))
    info=dict(fold=fold,writes=len(keys),anchors=len(keys)//3,queries=len(queries(fold)),
              inputs=digest(out/'list.csv'),poses=digest(out/'track.npz'),prior=digest(out/'prior.npz'),
              intrinsics=digest(out/'K.npy'))
    (out/'sealed.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)


def verify(root):
    meta=json.loads((root/'sealed.json').read_text())
    ids=keep(meta['fold'])
    rows=read(root/'list.csv')
    if ([int(r['id']) for r in rows]!=ids or any(r['map']!='1' for r in rows)
            or {f.name for f in (root/'frames').iterdir()}!={'sealed',*map(str,ids)}
            or (root/'frames/sealed').read_text().strip()!=meta['inputs']):
        raise ValueError('changed fold')
    for k,f in [('poses','track.npz'),('inputs','list.csv'),('prior','prior.npz'),('intrinsics','K.npy')]:
        if meta[k]!=digest(root/f):
            raise ValueError('inputs changed')
    for name in ('track','prior'):
        with np.load(root/(name+'.npz')) as z:
            if not np.array_equal(z['ids'],ids):
                raise ValueError('out-of-fold pose')
    return meta,rows


def go(action,root,out):
    meta,rows=verify(root)
    track=root/'track.npz'
    stream=[(int(r['id']),int(r['t']),T) for r,T in zip(rows,poses(track,keep(meta['fold'])),strict=True)]
    if action=='export':
        export(out,root/'frames',root/'list.csv',track,selected=stream)
    else:
        check(out,root/'list.csv',track,selected=stream)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('split','export','check'))
    p.add_argument('root',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    a=p.parse_args()
    if a.action=='split':
        for n in LAPS:
            folder=a.root/str(n)
            if not (folder/'sealed.json').exists():
                prepare(n,*a.files,folder)
            info,_=verify(folder)
            if info['fold']!=n:
                raise ValueError('fold label mismatch')
    else:
        go(a.action,a.root,*a.files)
