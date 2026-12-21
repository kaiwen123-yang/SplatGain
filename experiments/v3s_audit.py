"""Audit score scales and conditional plan choices. No refit or choice on the diagnostics."""
from pathlib import Path
from statistics import mean
import os
import numpy as np
import torch
from experiments.v3s_forks import PUB,read,publish
from experiments.v3p_train import example
from experiments.v3m_labels import losses
from splatgain.v3_learn_data import DEV,TRAIN
from splatgain.v3s_learn import ARMS,SEEDS,NAMES

def scale():
    root=Path(os.environ['VP'])/'run'
    rows=[]
    for p in read(PUB.parent/'v3p/prefixes.csv'):
        if p['role']!='fit':continue
        s,i=p['scene'],int(p['index'])
        assert s in TRAIN
        raw=torch.load(root/f'labels/{s}/{i}.pt',weights_only=True,map_location='cpu')
        assert raw['meta']['state']==p['state']
        ref=example(raw,'joint')
        for j,(active,birth,_,tests) in enumerate(raw['jobs']):
            val=[]
            for ix,(_,act,z,_) in enumerate(tests[:2]):
                ok=z[:,6]>0
                assert ok.any()
                g,h=losses(z)[ok].mean(0)
                score=torch.log1p(2*g)-torch.log1p(2*h)
                q=ref['target'][j,ix]
                assert abs(score-(q[0]-q[1]))<1.e-5
                val.append([float((z[ok,0]-z[ok,1]).mean()),float(g-h),float(score),
                            int(z[0,0]-z[0,1]),int(z[1,0]-z[1,1])])
            ok,rawscore,compressed,e4,e8=np.subtract(*val)
            rows.append(dict(scene=s,index=i,retained=int(active),structural=int(birth),target_delta=ok,
                        composite_delta=rawscore,log_delta=compressed,delta4=e4,delta8=e8))
    assert len(rows)==1152
    out=[]
    for s in ['all',*TRAIN]:
        sample=[r for r in rows if s=='all' or r['scene']==s]
        a,b,c,d,e=[np.array([r[key] for r in sample]) for key in ('target_delta','composite_delta','log_delta','delta4','delta8')]
        out.append(dict(scene=s,comparisons=len(a),tie=int((a==0).sum()),strong=int((abs(c)>.05).sum()),
          mismatch_before=int((a*b<0).sum()),mismatch_after=int((a*c<0).sum()),both_nonzero=int((d*e!=0).sum()),
          reversed=int((d*e<0).sum()),log_reorders=int((b*c<0).sum()),
          log_reorders_strong=int(((b*c<0)&(abs(c)>.05)).sum()),
          mismatch_strong=int(((a*c<0)&(abs(c)>.05)).sum())))
    publish(PUB,'target_audit',out)
    print(out[0])

def benefit():
    bank={(r['scene'],r['index'],r['h'],r['branch']):r for r in read(PUB/'forks.csv') if r['role']=='diagnostic'}
    assert len(bank)==672
    selected=read(PUB/'diagnostic.csv')
    result=[]
    for (role,names) in [('dev',DEV),('training',TRAIN)]:
        for a in ARMS:
            for h in ('4','8'):
                by=[]
                for s in names:
                    for k in SEEDS:
                        r=[v for v in selected if v['arm']==a and v['scene']==s and int(v['seed'])==k and v['h']==h]
                        assert len(r)==8
                        def change(v,c):
                            x=bank[s,v['index'],h,c]
                            assert v['valid']==x['valid']
                            return int(x['corrected'])-int(x['harm'])
                        valid=sum(int(v['valid']) for v in r)
                        assert valid>0
                        truth=sum(change(v,v['choice']) for v in r)
                        assert truth==sum(int(v['correct'])-int(v['harm']) for v in r)
                        # Exact mean over all 8! permutations of the SAME chosen plan labels.
                        null=sum(change(v,w['choice']) for v in r for w in r)/len(r)
                        upper=sum(max(change(v,c) for c in NAMES) for v in r)
                        assert upper>=truth and upper>=null-1.e-9
                        by.append(dict(scene=s,seed=k,valid=valid,improved=sum(change(v,v['choice'])>0 for v in r),
                           worse=sum(change(v,v['choice'])<0 for v in r),base=sum(v['choice']=='D' for v in r),
                           net_pp=100*truth/valid,shuffled_pp=100*null/valid,
                           personalized_pp=100*(truth-null)/valid,oracle_pp=100*upper/valid))
                keys=('net_pp','shuffled_pp','personalized_pp','oracle_pp')
                sums=('improved','worse','base')
                result.append(dict(split=role,arm=a,h=h,windows=len(by)*8,**{z:sum(v[z] for v in by) for z in sums},
                       **{z:mean(v[z] for v in by) for z in keys}))
                if a=='relation':print(result[-1])
    publish(PUB,'assignment_test',result)

if __name__=='__main__':
    torch.set_num_threads(1)
    scale();benefit()
