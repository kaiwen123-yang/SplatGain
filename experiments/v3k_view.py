"""Bind an offline v3k field to its colour layer, and replay arbitrary rigid T_wc cameras."""
from argparse import ArgumentParser
from pathlib import Path
import json,shutil
import numpy as np
from experiments.v3j_protocol import queries
from experiments.v3i_view import CameraMap
from experiments.v3h_render import decode,digest


def view(folder,arm,camera):
    info=json.loads((folder/'playback.json').read_text())
    meta=json.loads((folder/arm/'done.json').read_text())
    if (meta['poses']!=info['poses'] or meta['inputs']!=info['inputs'] or meta['groups']!=info['anchors']):
        raise ValueError('map changed')
    for name in ('background.npz','K.npy',arm+'/field.npz'):
        if info['files'][name]!=digest(folder/name):
            raise ValueError('changed field')
    renderer=CameraMap(folder/arm/'field.npz',folder/'background.npz',np.load(folder/'K.npy'),groups=meta['groups'])
    return renderer(camera)


def pack(work,models,vis,n,poses,mode):
    root=work/'splits'/str(n)
    dest=models/str(n)/'maps'
    state=json.loads((root/'sealed.json').read_text())
    X=np.load(poses/str(n)/'queries.npy')
    ids=queries(n)
    key=ids[len(ids)//2]
    if not np.isfinite(X[key]).all():
        key=next(i for i in ids if np.isfinite(X[i]).all())
    background=work/str(n)/'maps/background.npz'
    hashes={}
    for name,source in [('K.npy',root/'K.npy'),('background.npz',background)]:
        target=dest/name
        if not target.exists():shutil.copyfile(source,target)
        hashes[name]=digest(target)
        if digest(source)!=hashes[name]:raise ValueError('invalid copy')
    for arm in ('split','mlp','direct'):
        folder=vis/str(n)/'vis'/arm
        report=json.loads((folder/'rendered.json').read_text())
        if (report['inputs']!=state['inputs'] or report['track']!=state['poses'] or
                report['background']!=hashes['background.npz'] or report['views']!=digest(poses/str(n)/'queries.npy')):
            raise ValueError('different geometry')
        hashes[arm+'/field.npz']=report['model']
    np.save(dest/'sample.npy',X[key])
    (dest/'playback.json').write_text(json.dumps(dict(**state,sample=key,files=hashes),indent=2))
    rgb,z=view(dest,'split',X[key])
    expected=decode(vis/str(n)/'vis/split',key)
    if not np.array_equal(expected[0],rgb) or not np.array_equal(expected[1],z):
        raise ValueError('rendering mismatch')
    print(mode,n,'exact',key,hashes['split/field.npz'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest='action',required=True)
    a=sp.add_parser('view')
    a.add_argument('folder',type=Path)
    a.add_argument('out',type=Path)
    a.add_argument('--camera',type=Path)
    a.add_argument('--arm',choices=['split','mlp','direct'],default='split')
    b=sp.add_parser('pack')
    for key in ('work','models','vis','poses'):b.add_argument(key,type=Path)
    b.add_argument('mode')
    args=p.parse_args()
    if args.action=='view':
        T=np.load(args.camera or args.folder/'sample.npy')
        x,y=view(args.folder,args.arm,T)
        with args.out.open('xb') as f:np.savez(f,rgb=x,depth_m=y,T_wc=T)
    else:
        for n in (1,2,3):pack(args.work,args.models,args.vis,n,args.poses,args.mode)
