"""Which non-default proposals survive review? Compare locations only until histories fork."""
import os,sys,json,numpy as np
from pathlib import Path
from experiments.v3h_stream_report import read,publish
from experiments.v3u_forks import PUB,DATA,SCENES,TRAIN
from splatgain.v3u_learn import SEEDS

def activity(path):
    log=read(path/'events.csv')
    with np.load(path/'edit.npz') as z:
        fields={k:z[k] for k in ('actions','kept','stage','pose')}
    assert len(fields['actions'])==len(log)
    return log,fields

def equal(a,b):return (a==b).reshape(len(a),-1).all(1)

def first(cond):
    ids=np.flatnonzero(cond)
    return int(ids[0]) if len(ids) else len(cond)

def blocks():
    out=[]
    for n in (1,2,3):
        root=DATA.parent/'boards'/str(n)
        a,x=activity(root/'joint')
        combos=np.array([any(int(r['select_'+c]) for c in ('LA','LB','AB','LAB')) for r in a])
        active=np.array([not int(r['select_D']) for r in a])
        undo=np.array([int(r['extra_drop'])>0 for r in a])
        for k in ('anchor','pool','single','no_undo','isolated','blind','noregret'):
            b,y=activity(root/k)
            assert len(a)==len(b)
            changed=~equal(x['actions'],y['actions'])
            retained=~equal(x['kept'],y['kept'])
            corrected=~equal(x['pose'],y['pose'])
            assert not np.any(corrected&~retained)
            assert not np.any(~equal(x['stage'],y['stage'])&~changed)
            if k=='no_undo':
                assert not changed.any() and np.array_equal(undo,retained)
                assert sum(int(r['extra_drop']) for r in a)==int(((x['kept']<0)&(y['kept']>=0)).sum())
                assert sum(int(r['replacement']) for r in a)==int(((x['kept']>=0)&(y['kept']<0)).sum())
            if k=='single':assert np.array_equal(combos,changed)
            if k=='anchor':assert np.array_equal(active,changed)
            out.append(dict(fold=n,control=k,blocks=len(a),proposals=int(changed.sum()),
                  different_kept=int(retained.sum()),lost_on_review=int((changed&~retained).sum()),
                  review_only=int((~changed&retained).sum()),camera_change=int(corrected.sum()),
                  combo_proposed=int(combos.sum()),combo_survived=int((combos&retained).sum())))
    publish(PUB,'block_effects',out)
    for k in ('anchor','single','no_undo'):
        print(k,{name:sum(x[name] for x in out if x['control']==k) for name in ('proposals','different_kept','lost_on_review','review_only','camera_change')})

def streams():
    out=[]
    for s in SCENES:
        base=DATA/'maps'/s
        for seed in SEEDS:
            path=base/f'joint_{seed}'
            a,x=activity(path)
            sha=json.loads((path/'done.json').read_text())['output_sha']
            for k in ('anchor','pool','no_undo','single','blind','noregret','isolated','frequency','force','local'):
                peer=base/f"{k}_{0 if k=='anchor' else seed}"
                b,y=activity(peer)
                assert [r['index'] for r in a]==[r['index'] for r in b]
                changed=~equal(x['actions'],y['actions'])
                split=first(~equal(x['kept'],y['kept']))
                limit=min(split+1,len(a))
                assert all(a[j]['source']==b[j]['source'] for j in range(limit))
                assert equal(x['pose'],y['pose'])[:split].all()
                if k=='no_undo':assert not changed[:limit].any()
                if k=='single':
                    assert np.array_equal(changed[:limit],np.array([len(r['selected'])>1 for r in a[:limit]]))
                same=sha==json.loads((peer/'done.json').read_text())['output_sha']
                if split==len(a):assert same
                out.append(dict(scene=s,split='training' if s in TRAIN else 'dev',seed=seed,control=k,windows=len(a),
                    shared_history_windows=limit,first_offer=first(changed[:limit])+1 if changed[:limit].any() else '',
                    first_kept=split+1 if split<len(a) else '',first_frame=a[split]['index'] if split<len(a) else '',
                    offers_canceled_before_split=int(changed[:split].sum()),same_map=int(same)))
    publish(PUB,'trajectory_effects',out)
    print('paired',len(out))
if __name__=='__main__':
    if sys.argv[1]=='blocks':blocks()
    else:streams()
