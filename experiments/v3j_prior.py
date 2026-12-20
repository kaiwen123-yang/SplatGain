"""Recompute the old matcher, editor and coloured map on the two permitted laps."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from experiments.v3j_protocol import keep,verify
from experiments.v3i_build import run as build


def make(root,out,weights,stage):
    info,rows=verify(root)
    n=info['fold']
    keys=keep(n)
    out.mkdir(exist_ok=True,parents=True)
    ledger=out/'ledger'
    folder=out/'maps'
    if stage=='ledger':
        if not (ledger/'sealed.json').is_file():
            build(root,root/'frames',root/'prior.npz',root/'track.npz',ledger,4,fold=n)
        return
    rec=json.loads((ledger/'sealed.json').read_text())
    if (rec['trajectory']!=info['poses'] or rec['input_sha']!=info['inputs'] or rec['prior']!=info['prior']
            or rec['writes']!=len(keys) or rec['fold']!=n):
        raise ValueError('wrong ledger')
    folder.mkdir(exist_ok=True)
    if stage=='analytic':
        from experiments.v3i_map import build as analytic
        from experiments.v3i_radiance import build as radiance
        analytic(ledger,folder,4,['single','fused'])
        if not (folder/'background.npz').exists():
            radiance(root/'frames',root,root/'track.npz',folder/'bg.tmp.npz',anchors=keys[1::3])
            (folder/'bg.tmp.npz').replace(folder/'background.npz')
        return
    from experiments.v3i_apply import run
    from experiments.v3h_rebuild import Frozen
    class FoldStream(Frozen):
        def __init__(self):
            self.folder=root/'frames'
            self.K=np.load(root/'K.npy')
            self.times={int(r['id']):int(r['t']) for r in rows}
            self.hashes={int(r['id']):r['sha'] for r in rows}
            self.digest=info['inputs']
            self.order=keys
    run(ledger,root,root/'frames',root/'track.npz',weights,folder,['evidence'],3,partition=FoldStream())
    with np.load(folder/'evidence/field.npz') as model,np.load(root/'track.npz') as t:
        if not np.array_equal(model['anchors'],t['poses'][1::3]):
            raise ValueError('wrong anchors')
    print('fold',n,'eligible reviews',sum(i+5 in set(keys) for i in keys[1::3]),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','out','weights'):
        p.add_argument(k,type=Path)
    p.add_argument('stage',choices=['ledger','analytic','neural'])
    make(**vars(p.parse_args()))
