"""Measure visible divergence on sealed test views. Oracle uses labels for diagnosis only."""
import os,sys
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
from experiments.v3h_render import decode
from experiments.v3h_stream_report import read,publish
from experiments.v3e_measure import read as decompress
from experiments.v3j_protocol import queries
from experiments.v3l_external import SCENES
from splatgain.v3.tum import pairs
from splatgain.stream import read_frames


def divergence(truth,A,B):
    valid=(truth>=.3)&(truth<=8.)
    a,b=A[1][valid],B[1][valid]
    x,y=a>0,b>0
    diff=np.abs(a-b)
    es=[]
    for z,hit in [(a,x),(b,y)]:
        es.append(np.where(hit,np.minimum(1.,np.abs(z-truth[valid])),1.))
    baseline,learned=es
    good,best=baseline<=.10,learned<=.10
    return Counter(frames=1,valid=len(a),both=int((x&y).sum()),hit_flips=int((x!=y).sum()),
                   mm=int(((diff>=.001)&x&y).sum()),cm=int(((diff>=.01)&x&y).sum()),
                   rgb=int((np.abs(A[0].astype('i2')-B[0]).max(2)>=4).sum()),image=truth.size,
                   improved=int((best&~good).sum()),regressed=int((good&~best).sum()),
                   better_m=float(np.maximum(baseline-learned,0).sum()),worse_m=float(np.maximum(learned-baseline,0).sum()))


def study(name):
    root=Path(os.environ['COR'])
    data=Path(os.environ['DATA'])
    controls=['direct','split','pool']
    tallies={a:Counter() for a in controls}
    if name in SCENES:
        source=data/'data'/('rgbd_dataset_freiburg'+name)
        sequence=pairs(source)[0]
        folder=data/'scores'/name
        keys=[int(r['index']) for r in read(folder/'trace_11/per_view.csv')]
        def frames(k,arm):
            with np.load(folder/(arm+('_0' if arm=='direct' else '_11'))/f'{k}.npz') as q:
                return q['rgb'],q['z']
        def measured(k):return next(read_frames([sequence[k][2]],source)).depth.astype('d')
    else:
        n=int(name[-1])
        keys=queries(n)
        def measured(k):
            return decompress(root/f'indoor_check_1219/reference/{k}.depth',(480,640),'<u2')*.001
        def frames(k,arm):return decode(root/f'maps/{n}/vis'/arm,k)
    for k in keys:
        depth=measured(k)
        trace=frames(k,'trace')
        for a in controls:tallies[a].update(divergence(depth,frames(k,a),trace))
    rows=[]
    for a,v in tallies.items():
        pct=100./v['valid']
        rows.append(dict(scene=name,control=a,**v,changed1mm_pct=pct*(v['mm']+v['hit_flips']),
                         changed1cm_pct=pct*(v['cm']+v['hit_flips']),colour4_pct=100*v['rgb']/v['image'],
                         recovered_pp=pct*v['improved'],lost_pp=pct*v['regressed'],
                         oracle_cm=pct*v['better_m'],harm_cm=pct*v['worse_m']))
    print(name,rows[0]['changed1cm_pct'],rows[0]['recovered_pp'],rows[0]['lost_pp'],flush=True)
    return rows


if __name__=='__main__':
    cv2.setNumThreads(1)
    group=sys.argv[1]
    scenes=list(SCENES) if group=='tum' else ['lap'+group]
    publish(Path('results/v3l'),f'footprint_{group}',[r for s in scenes for r in study(s)])
