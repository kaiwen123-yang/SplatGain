"""Isolate trajectory effects with the original solver throughout. Count query-wise reversals."""
import numpy as np
from experiments.v3r_corridor import read,publish,source,pool,LAPS,PUB,MODES


def run():
    results=[]
    table={}
    for build in ['P0','P1']:
        for mode in MODES:
            table[build,mode]=pool(build,'joint',mode)[-1]
    for b,m,c,q in [('P1','X1','P0','X1'),('P1','X0','P0','X0'),('P1','L0','P0','L0'),
                    ('P1','X1','P0','L0'),('P1','X1','P0','X0'),('P0','X1','P0','X0'),
                    ('P1','X1','P1','G1'),('P0','L0','P0','X0')]:
        blocks=[]
        for n in LAPS:
            def data(x,y):
                rows=read(source(n,x,'joint',y)/'scores.csv')
                return np.array([[int(r[k]) for k in ['index','valid','ok10','miss','close','distant']] for r in rows])
            A,B=data(b,m),data(c,q)
            assert np.array_equal(A[:,:2],B[:,:2]) and (A[:,1]==A[:,2:].sum(1)).all()
            blocks.append((A,B))
        for fold,(A,B) in enumerate([(np.vstack([x for x,_ in blocks]),np.vstack([y for _,y in blocks]))]+blocks):
            valid=A[:,1]
            diff=A[:,2]-B[:,2]
            gain=100*diff/valid
            P=max(abs(100*(diff.sum()-diff)/(valid.sum()-valid)-100*diff.sum()/valid.sum()))
            record=dict(fold=fold,variant=b+m,base=c+q,views=len(A),valid=valid.sum(),net=diff.sum(),
                win=(diff>0).sum(),loss=(diff<0).sum(),tie=(diff==0).sum(),old=100*B[:,2].sum()/valid.sum(),
                new=100*A[:,2].sum()/valid.sum(),delta_pp=100*diff.sum()/valid.sum(),median_pp=np.median(gain),
                p10_pp=np.percentile(gain,10),p90_pp=np.percentile(gain,90),loo_swing_pp=P,
                missing_delta=(A[:,3]-B[:,3]).sum(),close_delta=(A[:,4]-B[:,4]).sum(),
                distant_delta=(A[:,5]-B[:,5]).sum())
            if not fold:
                for t in ('ok10_pct','mae_cm','edge10_pct','psnr','lpips','miss_pct'):
                    record[t+'_change']=table[b,m][t]-table[c,q][t]
                assert abs(record['ok10_pct_change']-record['delta_pp'])<1.e-8
                print(record['variant'],record['base'],round(record['delta_pp'],5),record['win'],record['loss'],record['net'])
            results.append(record)
    publish(PUB,'trajectory_effect',results)


if __name__=='__main__':run()
