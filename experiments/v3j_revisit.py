"""Cross-fold consistency diagnostic. Valid exclusively for a shared world frame."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
from splatgain.odometry import project
from experiments.v3j_protocol import lap
from experiments.v3i_revisit import summarize
from experiments.v3h_render import decode,digest
from experiments.v3e_paired import save


def run(work,views,Kfile,pair_file,cache,out):
    cache.mkdir(parents=True,exist_ok=True)
    points=np.load(pair_file)
    if len(points)!=15829 or any(lap(i)==lap(j) or not lap(i)*lap(j) for i,j in points[:,1:3]):
        raise ValueError('expected the registered cross-lap pairs')
    K=np.load(Kfile)
    cameras=np.load(views)
    methods=['evidence','joint','physical','go']
    samples={key:np.zeros((2,len(points))) for key in methods}
    batches=defaultdict(list)
    for side in (0,1):
        xyz=points[:,3+side*3:6+side*3]
        loc=np.rint(project(xyz,K)).astype(int)
        for n,k in enumerate(points[:,side+1].astype(int)):
            batches[k].append((side,n,*loc[n]))
    for fold in (1,2,3):
        for key in methods:
            m=json.loads((work/str(fold)/'vis'/key/'rendered.json').read_text())
            if m['views']!=digest(views) or m['K']!=digest(Kfile) or m['fold']!=fold:
                raise ValueError('cannot pool different coordinate frames')
    def sample(k):
        for key in methods:
            z=decode(work/str(lap(k))/'vis'/key,k)[1]
            for side,n,u,v in batches[k]:
                samples[key][side,n]=z[v,u]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(sample,sorted(batches)))
    paths={}
    for key,data in samples.items():
        paths[key]=cache/(key+'.npy')
        np.save(paths[key],data)
    stats=summarize(points,cameras,paths)
    save(out,stats)
    for r in stats[::2]:
        print(r,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('work','views','Kfile','pair_file','cache','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
