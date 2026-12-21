"""Regenerate all non-shared TUM inputs for the film or validate them before retirement."""
from pathlib import Path
import os,sys
import numpy as np
import cv2,torch
from experiments.v3q_stream import DATA,SCENES
from experiments.v3q_controls import directory,read
from experiments.v3q_eval import SHOW
from experiments.v3l_score import field,query_list,render


@torch.inference_mode()
def run(verify):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    total=0
    for s in SCENES:
        queries=[(i,v) for i,v in query_list(s) if v.pose is not None]
        for a in [*SHOW,'coupled','adaptive']:
            k=0 if a=='direct' else 11
            src=directory(s,a,k) if a in ('coupled','adaptive') else DATA/f'maps/{s}/{a}_{k}'
            z=DATA/f'scores/{s}/{a}_{k}'
            q,=read(z/'summary.csv')
            params,sha,track,_=field(src,False)
            assert q['map_sha']==sha and q['track']==track and int(q['views'])==len(queries)
            for i,v in queries:
                p=z/f'{i}.npz'
                if not verify and p.is_file():continue
                rgb,depth=render(params,v)
                if verify:
                    with np.load(p) as rec:
                        assert np.array_equal(rgb,rec['rgb']) and np.array_equal(depth,rec['z'])
                else:
                    with p.open('xb') as h:np.savez(h,rgb=rgb,z=depth)
                total+=1
        print(s,total,flush=True)
    if verify:assert total==1722


if __name__=='__main__':run('--verify' in sys.argv)
