"""Replay a verified v3j map from the private fold directory, without any recording."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from experiments.v3i_view import CameraMap
from experiments.v3h_render import digest


def replay(folder,out,camera=None,arm='joint'):
    meta=json.loads((folder/arm/'done.json').read_text())
    pack=json.loads((folder/'replay.json').read_text())
    if (meta['fold']!=pack['fold'] or meta['inputs']!=pack['inputs'] or
            meta['poses']!=pack['poses'] or meta['groups']!=pack['anchors']):
        raise ValueError('mismatched fold')
    bg='budget_background.npz' if arm.startswith('small_') else 'background.npz'
    for key in ('K.npy',bg,arm+'/field.npz'):
        if digest(folder/key)!=pack['hashes'][key]:
            raise ValueError('different map or calibration')
    pose=np.load(camera if camera is not None else folder/'sample.npy')
    viewer=CameraMap(folder/arm/'field.npz',folder/bg,np.load(folder/'K.npy'),groups=meta['groups'])
    rgb,z=viewer(pose)
    with out.open('xb') as f:
        np.savez(f,T_wc=pose,rgb=rgb,depth_m=z)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--camera',type=Path)
    p.add_argument('--arm',default='joint',choices=['joint','constant','fixed_pose','local',
                           'numeric','checked_joint','checked_numeric','small_joint','small_direct'])
    replay(**vars(p.parse_args()))
