"""Attribute foregone utility to ranking/abstention, follow-up policy and combination constraints."""
from itertools import permutations
from statistics import mean
import numpy as np
from experiments.v3u_forks import PUB,read,publish,NAMES,SCENES,TRAIN,H
from splatgain.v3u_learn import ARMS,SEEDS

METHODS=(*ARMS,'force','single','open')
POLICIES=('policy','isolated','direct','random')
def reduction(raw,names,keys):
    buckets={}
    for r in raw:
        name=tuple(r[q] for q in names)
        buckets.setdefault(name,[]).append(r)
    return [dict(**dict(zip(names,n)),n=len(v),**{k:mean(float(r[k]) for r in v) for k in keys})
            for n,v in buckets.items()]

def calc():
    choices=read(PUB/'diagnostic.csv')
    assert len(choices)==12096
    data={(r['scene'],r['arm'],int(r['seed']),int(r['index']),r['follow'],int(r['h'])):r for r in choices}
    assert len(data)==len(choices)
    raw=[r for r in read(PUB/'branches.csv') if r['role']=='diagnostic']
    grid={(r['scene'],int(r['index']),r['choice'],r['follow'],int(r['h'])):r for r in raw}
    assert len(grid)==3584
    perm=np.array(list(permutations(range(8))))
    outcomes=[]
    gates=[]
    interaction=[]
    agreement=[]
    for s in SCENES:
        windows=sorted({int(r['index']) for r in raw if r['scene']==s})
        assert len(windows)==8
        split='training' if s in TRAIN else 'dev'
        legal=np.array([[int(grid[s,i,c,'policy',5]['allowed']) for c in NAMES] for i in windows],bool)
        for ii,i in enumerate(windows):
            for j,name in enumerate(NAMES):
                if not legal[ii,j]:continue
                val={mode:grid[s,i,name,mode,7] for mode in POLICIES}
                count=lambda r:int(int(r['first'])>0)+int(int(r['second'])>0)
                first=val['policy']
                agreement.append(dict(split=split,scene=s,index=i,choice=name,policy_events=count(first),
                    randomized_events=count(val['random']),exact_count=int(count(first)==count(val['random'])),
                    first=int(first['first']),second=int(first['second']),migrated=int(first['migrated_at_6']),
                    shared=int(first['shared_writes']),changed=int(first['owner_changes'])))
        for h in H:
            matrices={}
            for follow in POLICIES:
                v=np.array([[int(grid[s,i,c,follow,h]['net'])*100./int(grid[s,i,c,follow,h]['valid']) for c in NAMES] for i in windows])
                matrices[follow]=v
                assert not v[:,0].any()
                for t,i in enumerate(windows):
                    high=float(v[t,legal[t]].max())
                    single=float(v[t,legal[t]&np.array([1,1,1,0,1,0,0,0],bool)].max())
                    indices=[j for j in (3,5,6,7) if legal[t,j]]
                    terms=[float(v[t,j]-sum(v[t,z] for z in (1,2,4) if j&z)) for j in indices]
                    interaction.append(dict(scene=s,split=split,index=i,h=h,follow=follow,upper=high,
                        single_upper=single,combo_gain=high-single,better=int(high-single>1.e-12),
                        available=len(terms),abs_interaction=mean(abs(z) for z in terms) if terms else 0.))
            for a in METHODS:
                for seed in SEEDS:
                    chosen=np.array([NAMES.index(data[s,a,seed,i,'policy',h]['choice']) for i in windows])
                    assert legal[np.arange(8),chosen].all()
                    # Permute eight observed actions among the eight sites of one sequence. Keep only feasible bijections.
                    assignment=chosen[perm]
                    assignment=assignment[legal[np.arange(8)[None],assignment].all(1)]
                    assert len(assignment)
                    probs=np.stack([np.bincount(assignment[:,j],minlength=8)/len(assignment) for j in range(8)])
                    assert np.allclose(probs.sum(0),np.bincount(chosen,minlength=8))
                    for follow,v in matrices.items():
                        actual=v[np.arange(8),chosen]
                        for t,i in enumerate(windows):
                            row=data[s,a,seed,i,follow,h]
                            assert NAMES.index(row['choice'])==chosen[t]
                            assert abs(actual[t]-100*(int(row['fixed'])-int(row['damaged']))/int(row['valid']))<1.e-9
                        expected=(probs*v).sum(1)
                        outcomes.append(dict(scene=s,split=split,arm=a,seed=seed,h=h,follow=follow,permutations=len(assignment),
                            active=int((chosen!=0).sum()),gain_pp=actual.mean(),matched_pp=expected.mean(),
                            allocation_pp=(actual-expected).mean(),wins=int((actual>0).sum()),losses=int((actual<0).sum())))
                        if a!='joint':continue
                        for t,i in enumerate(windows):
                            f=NAMES.index(data[s,'force',seed,i,follow,h]['choice'])
                            assert chosen[t] in (f,0)
                            gain=v[t,f]
                            upper=v[t,legal[t]].max()
                            rank=upper-max(gain,0)
                            gate=max(gain,0)-actual[t]
                            assert abs(rank+gate+actual[t]-upper)<1.e-8 and min(gate,rank)>=-1.e-8
                            alt=matrices['isolated'][t,chosen[t]]
                            gates.append(dict(scene=s,split=split,index=i,seed=seed,h=h,follow=follow,
                              active=int(chosen[t]!=0),selected=NAMES[chosen[t]],proposed=NAMES[f],benefit=actual[t],
                              forced=gain,upper=upper,ranking=rank,gate=gate,missed=int(chosen[t]==0 and gain>0),
                              avoided=int(chosen[t]==0 and gain<0),isolated=alt,reversal=int(alt*actual[t]<0)))
    publish(PUB,'permutation',outcomes)
    publish(PUB,'timing',gates)
    publish(PUB,'followup',agreement)
    publish(PUB,'allocation',reduction(outcomes,('split','arm','h','follow'),('gain_pp','matched_pp','allocation_pp','active','wins','losses')))
    publish(PUB,'foregone',reduction(gates,('split','h','follow'),('benefit','upper','ranking','gate','active','missed','avoided','isolated','reversal')))
    publish(PUB,'combinations',reduction(interaction,('split','h','follow'),('upper','single_upper','combo_gain','better','available','abs_interaction')))
    print('diagnostic',len(outcomes),len(gates),'matched follow-up count',sum(r['exact_count'] for r in agreement),'of',len(agreement))
if __name__=='__main__':calc()
