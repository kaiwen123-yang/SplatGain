"""After the writer is sealed, split non-edge pixels by distance to a reference depth change."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import os,cv2,numpy as np
from experiments.v3l_score import query_list,measured
from experiments.v3u_forks import PUB,read,publish,TRAIN,SCENES
from experiments.v3u_report import locate
from splatgain.v3u_learn import SEEDS

BANDS=('edge','within4','four_to_sixteen','beyond16')
def run():
    os.chdir(os.environ['DATA'])
    cv2.setNumThreads(1)
    details=[]
    for s in SCENES:
        fr=[(i,q) for i,q in query_list(s) if q.pose is not None]
        zones=[]
        for i,v in fr:
            valid,z,edge=measured(v)
            grid=np.zeros_like(valid,dtype='u1')
            grid[valid]=edge
            length=cv2.distanceTransform(1-grid,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[valid]
            bands=np.select((edge,length<=4,length<=16),(0,1,2),default=3)
            assert np.array_equal(bands==0,edge)
            zones.append(bands.astype('u1'))
        for k in SEEDS:
            def mask(a):
                seed=0 if a in ('fusion','ddd') else k
                root,key=locate(a,seed)
                d=root/f'scores/{s}/{key}_{seed}'
                r=read(d/'per_view.csv')
                x=np.fromfile(d/'correct.bin','u1')
                p=0
                out=[]
                for ((i,_),band,v) in zip(fr,zones,r,strict=True):
                    n=len(band)
                    size=(n+7)//8
                    group=np.unpackbits(x[p:p+size],count=n).astype(bool)
                    p+=size
                    assert int(v['index'])==i and int(v['valid'])==n
                    assert group.sum()==int(v['ok10']) and group[band==0].sum()==int(v['edge10'])
                    out.append(group)
                assert p==len(x)
                return out
            plain=mask('fusion')
            pred=mask('joint')
            for a in ('snet','tnet','ddd','pool','no_undo','blind','noregret','isolated'):
                base=mask(a)
                tally=np.zeros((4,6),'i8')
                for b,y,x,group in zip(plain,pred,base,zones,strict=True):
                    for i,v in enumerate((np.ones_like(y),y&~x,x&~y,b&~y,b&~x,~b&y)):
                        tally[:,i]+=np.bincount(group[v],minlength=4)
                for region,t in zip(BANDS,tally,strict=True):
                    count,fix,harm,new,old,won=map(int,t)
                    details.append(dict(scene=s,seed=k,control=a,band=region,n=count,valid=int(tally[:,0].sum()),
                                      fix=fix,harm=harm,lost_vs_fusion=new,old_lost=old,recovered_vs_fusion=won))
    assert len(details)==672
    out=[]
    for split in ('dev','training'):
        for a in ('snet','tnet','ddd','pool','no_undo','blind','noregret','isolated'):
            vals=[]
            for b in BANDS:
                pick=[v for v in details if (v['scene'] in TRAIN)==(split=='training') and v['band']==b and v['control']==a]
                def ratio(num,den):
                    return 100*mean(num(v)/v[den] for v in pick if v[den])
                net=lambda v:v['fix']-v['harm']
                harm=lambda v:v['lost_vs_fusion']-v['old_lost']
                row=dict(split=split,control=a,band=b,share_pct=ratio(lambda v:v['n'],'valid'),
                         rate_pp=ratio(net,'n'),whole_pp=ratio(net,'valid'),
                         harm_rate_pp=ratio(harm,'n'),harm_whole_pp=ratio(harm,'valid'))
                vals.append(row);out.append(row)
            expected,=[u for u in read(PUB/'paired.csv') if u['arm']=='joint' and u['control']==a
                       and u['split']==split and u['metric']=='ok10_pct']
            assert abs(sum(u['whole_pp'] for u in vals)-float(expected['improvement']))<1.e-7
            expected,=[u for u in read(PUB/'paired.csv') if u['arm']=='joint' and u['control']==a
                       and u['split']==split and u['metric']=='harm_pp']
            assert abs(sum(u['harm_whole_pp'] for u in vals)+float(expected['improvement']))<1.e-7
    publish(PUB,'distance',out)
    publish(PUB,'distance_scenes',details)
if __name__=='__main__':run()
