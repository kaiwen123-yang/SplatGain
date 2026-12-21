"""When does an online proposal first change D's committed writes, and was it initially reversible?
Do not compare UID rows across later diverging maps. A switch of options is not a switch of fields.
"""
from statistics import mean
import numpy as np
from experiments.v3t_stream import DATA,JOBS,ORDER,NAMES,read
from experiments.v3t_forks import PUB,TRAIN,publish

def records(s,a,k):
    folder=DATA/f'maps/{s}/{a}_{k}'
    rows=read(folder/'events.csv')
    with np.load(folder/'edit.npz') as z:
        return rows,{name:z[name] for name in ('actions','kept','pose','child')}

def run():
    output=[]
    for s in ORDER:
        direct,raw=records(s,'anchor',0)
        for a,k in JOBS:
            if a=='anchor':continue
            ev,v=records(s,a,k)
            assert [t['index'] for t in ev]==[t['index'] for t in direct]
            prev=False
            onset=commit=aligned=0
            action_changes=visible=positive=0
            compressed=[]
            for j,(row,d) in enumerate(zip(ev,direct,strict=True)):
                if int(row['tail']):continue
                active=row['selected']!='D'
                if active:
                    if not onset:onset=j+1
                    # Adjacent windows are two writes apart.
                    compressed.append(j)
                visible+=int(row['edge_candidates'])
                action_changes+=int(int(row['changed'])>0)
                positive+=int(float(row['margin'])>0)
                if not prev:
                    assert row['source']==d['source']
                    aligned+=1
                    if not active:assert np.array_equal(v['actions'][j],raw['actions'][j])
                    # Equal retained labels can still yield different continuous shifts.
                    if active:
                        assert ((v['actions'][j]!=raw['actions'][j]).sum()==int(row['changed']))
                        prev=True
                if not commit and (not np.array_equal(v['kept'][j],raw['kept'][j]) or
                                   not np.array_equal(v['pose'][j],raw['pose'][j])):
                    commit=j+1
            if onset:assert not commit or onset<=commit
            else:assert not commit
            diff=np.diff(compressed)*2
            output.append(dict(scene=s,arm=a,seed=k,mature=len(ev)-1,intervene=len(compressed),
               alternatives_with_discrete_change=action_changes,positive_scores=positive,
               before_or_at_first=aligned,first_choice=onset,first_divergent_label_or_pose=commit,
               transitions=len(diff),within_eight=int((diff<=8).sum()),before_eight=int((diff<8).sum()),
               supported_groups=visible))
    assert len(output)==189
    publish(PUB,'schedule',output)
    summary=[]
    for split in ('dev','training'):
        for a in sorted({r['arm'] for r in output}):
            q=[r for r in output if r['arm']==a and (r['scene'] in TRAIN)==(split=='training')]
            total=lambda key:sum(t[key] for t in q)
            summary.append(dict(split=split,arm=a,sequences=len(q),no_intervention=sum(t['intervene']==0 for t in q),
                interventions=total('intervene'),mature=total('mature'),rate_pct=100*total('intervene')/total('mature'),
                changes=total('alternatives_with_discrete_change'),consecutive_pairs=total('transitions'),
                within_eight=total('within_eight'),before_eight=total('before_eight'),
                percent_before_eight=100*total('before_eight')/max(1,total('transitions'))))
    publish(PUB,'schedule_summary',summary)
    for r in summary:
        if r['arm']=='selective':print(r,flush=True)
if __name__=='__main__':run()
