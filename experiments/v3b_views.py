"""Recover all 15 desk2 queries locally and match the three scored endpoint maps."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from experiments.v3_map_seed import SeedMap, arrays, pairs, queries, read, setup
from splatgain.v3b_map_projection import BoundedTiled


def run(a):
    setup()
    engine=BoundedTiled('cpu')
    a.output.mkdir(parents=True,exist_ok=False)
    models={k:arrays(SeedMap.load(a.source/k/'end.npz')) for k in ('base','direct','review')}
    expected={(int(r['index']),r['arm']):r for r in read(a.source/'score_bounded_end.csv')}
    packets,_=pairs(a.root)
    for i,q in queries(a.root,packets):
        data=dict(rgb=np.rint(255*q.rgb).astype('uint8'))
        for name,field in models.items():
            im=engine(field,q.K,q.pose,q.size)[0]
            z=im[...,5]
            valid=q.depth>0
            hit=valid & (z>0) & np.isfinite(z)
            mask=np.zeros(valid.shape,dtype='uint8')
            mask[valid]=1
            mask[hit]=2
            mask[hit & (z < q.depth.astype(float)-.1)]=3
            mask[hit & (z > q.depth.astype(float)+.1)]=4
            row=expected[i,name]
            for c,k in enumerate(('miss','ok10','near','far'),1):
                if int((mask==c).sum())!=int(row[k]):
                    raise ValueError((i,name,k))
            if int(hit.sum())!=int(row['hit']):
                raise ValueError('changed depth support')
            data[name]=np.rint(np.clip(im[...,:3],0,1)*255).astype('uint8')
            data[name+'_mask']=mask
        np.savez_compressed(a.output/f'{i:04}.npz',**data)
        print(i,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for flag in ('source','root','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    run(parser.parse_args())
