"""Render sealed maps with the commanded holdout cameras; no sensor measurements."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import torch
from experiments.v3h_render import digest,run as static
from experiments.v3i_view import CameraMap
from experiments.v3j_protocol import queries


def encode(dest,k,rgb,z):
    import lz4.frame
    if rgb.shape!=(480,640,3) or z.shape!=(480,640) or not np.isfinite(z).all() or (z<0).any():
        raise ValueError('invalid pixel values')
    if rgb.dtype!=np.uint8:
        raise ValueError('unexpected colour coding')
    tmp=dest/f'{k}.tmp'
    tmp.write_bytes(lz4.frame.compress(rgb.tobytes()+z.astype('<f4').tobytes()))
    tmp.replace(dest/str(k))


@torch.inference_mode()
def render(root,work,maps,views,out,arm):
    import gsplat
    torch.set_num_threads(1)
    info=json.loads((root/'sealed.json').read_text())
    fold=info['fold']
    frames=queries(fold)
    out=out/arm
    out.mkdir(exist_ok=True,parents=True)
    K=root/'K.npy'
    X=np.load(views)
    if arm=='go':
        receipt=json.loads((maps/'go.json').read_text())
        field=maps/'GOFusion.ply'
        if receipt['writes']!=info['writes'] or digest(field)!=receipt['sha']:
            raise ValueError('wrong GOFusion map')
        static(field,views,K,out,frames=frames)
        meta=json.loads((out/'rendered.json').read_text())
        if meta['points']!=receipt['points']:
            raise ValueError('point count mismatch')
        meta['extra_points']=0
    else:
        learned=arm not in ('evidence','single','fused','physical')
        source=(maps if learned else work)/'maps'/arm
        field=source/'field.npz'
        bg=(maps/'maps/budget_background.npz' if arm in ('small_direct','small_joint')
            else work/'maps/background.npz')
        stats=json.loads((source/'done.json').read_text())
        if (stats['version']!=arm or stats['groups']!=info['anchors'] or
                (learned and (stats['poses']!=info['poses'] or stats['inputs']!=info['inputs']))):
            raise ValueError('wrong map or recipe')
        model=CameraMap(field,bg,np.load(K),groups=info['anchors'])
        with np.load(root/'track.npz') as t:
            if not np.array_equal(t['poses'][1::3],model.poses):
                raise ValueError('incorrect anchor set')
        meta=dict(model=digest(field),views=digest(views),K=digest(K),gsplat=gsplat.__version__,
                  queries=len(frames),missing=0,points=len(model.p[0]),extra_points=len(model.b[0]),
                  background=digest(bg))
        for count,k in enumerate(frames):
            if not np.isfinite(X[k]).all():
                meta['missing']+=1
                rgb=np.zeros((480,640,3),'u1')
                z=np.zeros((480,640),'f')
            else:
                rgb,z=model(X[k])
            encode(out,k,rgb,z)
            if count%100==0:
                print(fold,arm,count,flush=True)
    meta.update(fold=fold,arm=arm,inputs=info['inputs'],track=info['poses'])
    if {int(p.name) for p in out.iterdir() if p.name.isdigit()}!=set(frames):
        raise ValueError('unexpected frame list')
    (out/'rendered.json').write_text(json.dumps(meta,indent=2))
    print(arm,meta,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('root','work','maps','views','out'):
        p.add_argument(name,type=Path)
    p.add_argument('arm')
    render(**vars(p.parse_args()))
