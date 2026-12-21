"""A matched-frequency diagnostic retaining validity at every prefix and exact plan counts."""
from itertools import permutations
from statistics import mean
import numpy as np
from experiments.v3t_forks import read,publish,TRAIN,SCENES,PUB,NAMES
from splatgain.v3t_learn import ARMS,SEEDS

def collect():
    forks=read(PUB/'forks.csv')
    bank={(r['scene'],int(r['index']),r['branch'],int(r['h'])):r for r in forks}
    assert len(bank)==5504
    selected=read(PUB/'diagnostic.csv')
    perm=np.array(list(permutations(range(8))),dtype=np.int16)
    outputs=[]
    for a in (*ARMS,'open','force'):
        for s in SCENES:
            for k in SEEDS:
                for h in (4,8):
                    used=[r for r in selected if r['scene']==s and r['arm']==a and int(r['seed'])==k and int(r['h'])==h]
                    assert len(used)==8 and len({r['index'] for r in used})==8
                    vals=[[bank[s,int(r['index']),u,h] for u in NAMES] for r in used]
                    assert all(x['role']=='diagnostic' for y in vals for x in y)
                    arr=lambda name:np.array([[int(x[name]) for x in y] for y in vals])
                    idx=np.array([NAMES.index(t['choice']) for t in used])
                    rows=np.arange(8)
                    valid=arr('eligible').astype(bool)
                    assert valid[rows,idx].all() and valid[:,0].all()
                    plans=idx[perm]
                    legal=plans[valid[rows,plans].all(1)]
                    assert len(legal)>0
                    count=arr('valid')[:,0].sum()
                    diff=arr('corrected')-arr('harm')
                    assert sum(int(r['fixed'])-int(r['damaged']) for r in used)==diff[rows,idx].sum()
                    net=100*diff[rows,idx].sum()/count
                    null=100*diff[rows,legal].sum(1).mean()/count
                    upper=100*np.where(valid,diff,-np.inf).max(1).sum()/count
                    assert upper>=max(net,null)-1.e-9
                    edge=arr('edge_fixed')-arr('edge_harmed')
                    outputs.append(dict(scene=s,seed=k,arm=a,h=h,active=int((idx!=0).sum()),
                        permutations=len(legal),net_pp=net,permuted_pp=null,selection_pp=net-null,oracle_pp=upper,
                        edge_pp=100*edge[rows,idx].sum()/arr('edge')[:,0].sum(),
                        interior_pp=100*(diff-edge)[rows,idx].sum()/(count-arr('edge')[:,0].sum()),
                        corrected_pp=100*arr('corrected')[rows,idx].sum()/count,
                        damaged_pp=100*arr('harm')[rows,idx].sum()/count))
    summary=[]
    for split in ['dev','training']:
        for a in (*ARMS,'open','force'):
            for h in (4,8):
                z=[r for r in outputs if r['arm']==a and r['h']==h and (r['scene'] in TRAIN)==(split=='training')]
                summary.append(dict(split=split,arm=a,h=h,cases=8*len(z),active=sum(u['active'] for u in z),
                    **{key:mean(u[key] for u in z) for key in ('net_pp','permuted_pp','selection_pp','oracle_pp','edge_pp','interior_pp','corrected_pp','damaged_pp')}))
    for row in summary:
        if row['arm']=='selective':print(row)
    publish(PUB,'matched',outputs)
    publish(PUB,'assignment',summary)
if __name__=='__main__':collect()
