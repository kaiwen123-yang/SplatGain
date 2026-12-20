"""Bind sealed fields, camera index, colour layer and intrinsics; verify exact RGB and Z."""
from argparse import ArgumentParser
from pathlib import Path
import json
import shutil
import numpy as np
from experiments.v3j_protocol import queries
from experiments.v3h_render import digest,decode
from experiments.v3j_view import replay


def pack(root,work,models,views,n):
    info=json.loads((root/'sealed.json').read_text())
    X=np.load(views)
    frames=queries(n)
    k=frames[len(frames)//2]
    if not np.isfinite(X[k]).all():
        k=next(i for i in frames if np.isfinite(X[i]).all())
    np.save(models/'sample.npy',X[k])
    for key,src,expected in [('K.npy',root/'K.npy',info['intrinsics']),
             ('background.npz',work/'maps/background.npz',digest(work/'maps/background.npz'))]:
        dst=models/key
        if not dst.exists():
            shutil.copyfile(src,dst)
        if digest(dst)!=expected:
            raise ValueError('copy mismatch')
    hashes={'background.npz':digest(models/'background.npz'),'K.npy':info['intrinsics']}
    for folder in sorted(models.iterdir()):
        if not (folder/'done.json').is_file():
            continue
        arm=folder.name
        settings=json.loads((work/'vis'/arm/'rendered.json').read_text())
        if settings['views']!=digest(views) or settings['inputs']!=info['inputs']:
            raise ValueError('rendered with a different input')
        name='budget_background.npz' if arm.startswith('small_') else 'background.npz'
        if name not in hashes:
            hashes[name]=digest(models/name)
        if hashes[name]!=settings['background']:
            raise ValueError('different backing layer')
        hashes[arm+'/field.npz']=settings['model']
    (models/'replay.json').write_text(json.dumps(dict(**info,hashes=hashes,sample=k),indent=2))
    temp=models/'replay_check.npz'
    replay(models,temp)
    x,y=decode(work/'vis/joint',k)
    with np.load(temp) as f:
        if not np.array_equal(f['rgb'],x) or not np.array_equal(f['depth_m'],y):
            raise ValueError('different rendering')
    print('exact',n,k,hashes['joint/field.npz'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','work','models','views'):
        p.add_argument(k,type=Path)
    p.add_argument('n',type=int)
    pack(**vars(p.parse_args()))
