"""Recreate transient TUM video inputs on D57 from verified terminal maps, without fitting."""
import os,sys
from pathlib import Path
import numpy as np
import torch,cv2
from experiments.v3o_stream import SCENES
from experiments.v3l_score import render,field,query_list,read


@torch.inference_mode()
def run(verify):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    total=0
    for s in SCENES:
        cameras={i:q for i,q in query_list(s) if q.pose is not None}
        for a in ('direct_0','surface_11','mlp_11','wait_11','trust_11','synchronized_11'):
            folder=Path('maps')/s/a
            out=Path('scores')/s/a
            f,key,track,n=field(folder,False)
            row,=read(out/'summary.csv')
            if key!=row['map_sha'] or track!=row['track'] or len(cameras)!=int(row['views']):
                raise ValueError('different field')
            for i,q in cameras.items():
                path=out/f'{i}.npz'
                if not verify and path.exists():continue
                rgb,z=render(f,q)
                if verify:
                    with np.load(path) as r:
                        assert np.array_equal(r['rgb'],rgb) and np.array_equal(r['z'],z)
                else:
                    with path.open('xb') as h:np.savez(h,rgb=rgb,z=z)
                total+=1
        print(s,total,flush=True)
    if verify:assert total==1722


if __name__=='__main__':run('--verify' in sys.argv)
