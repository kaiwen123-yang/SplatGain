"""Post-seal trajectory checks and a synthetic edge corruption test, never used for selection."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from experiments.v3e_paired import save
from experiments.v3g_graph import refit,corrupt
from experiments.v3f_paths import query_cameras,score
from splatgain.odometry import transform


def compare(root,original,prior,capture,reference,pairs,out):
    info=json.loads((root/'sealed.json').read_text())
    with np.load(root/'graph.npz') as f:
        ids,proposal=f['ids'],f['poses']
    with np.load(root/'edges.npz') as f:
        edges=[(int(j),int(i),v) for (i,j),v in zip(f['ij'],f['T'],strict=True)]
    if len(edges)!=info['edges'] or any(i-j<=1280 or i%8 or j%8 for j,i,_ in edges):
        raise ValueError('unverified edges')
    def load(path):
        with np.load(path) as f:
            if not np.array_equal(f['ids'],ids):
                raise ValueError('changed trajectory stamps')
            return f['poses']
    base=load(original)
    tests=dict(v3g=load(prior),v3i=proposal)
    for j in (0,len(edges)//2,len(edges)-1):
        tests[f'injected_{j+1}']=refit((ids,base,corrupt(edges,j),'warm'))[0]
    ns=np.load(capture/'eval_ns.npy')
    C=np.load(reference)
    pts=np.load(pairs)
    if len(pts)!=15829 or len(ids)!=8923:
        raise ValueError('different reference subset')
    results=[]
    for label,path in tests.items():
        data=dict(zip(ids,path))
        stats,_,_=score(data,C,ids,ns)
        views=query_cameras(data,ns)
        if len(views)!=1270:
            raise ValueError('changed gaps')
        errors=[]
        for n in range(411):
            v=pts[pts[:,0]==n]
            i,j=map(int,v[0,1:3])
            p=transform(v[:,3:6],views[i])
            q=transform(v[:,6:],views[j])
            errors.append(np.median(np.linalg.norm(p-q,axis=1)))
        results.append(dict(arm=label,edges=15 if label=='v3g' else len(edges),pairs=len(errors),
                            median_m=np.median(errors),p90_m=np.percentile(errors,90),**stats))
        print(label,results[-1]['median_m'],stats['ate_rmse_m'],flush=True)
    save(out,results)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    for k in ('root','original','prior','capture','reference','pairs','out'):
        ap.add_argument(k,type=Path)
    compare(**vars(ap.parse_args()))
